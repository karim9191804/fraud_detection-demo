"""Deterministic forward temporal folds and an independent frozen holdout."""

import hashlib
import json
import platform
import sys
from datetime import datetime, timedelta
from importlib.metadata import PackageNotFoundError, version

from fraudguard.contracts.evaluation import EvaluationSample
from fraudguard.contracts.feature import FeatureExecutionConfigV2
from fraudguard.contracts.label_history import LabelHistoryStore
from fraudguard.contracts.transaction_v2 import BankingPostingV2
from fraudguard.evaluation.cold_start import assign_cohorts, summarize_cohorts
from fraudguard.evaluation.config import TemporalEvaluationConfig
from fraudguard.evaluation.manifests import EvaluationManifest, ExclusionRecord, FoldManifest
from fraudguard.feature_store.coverage_v2 import CoverageHistoryStore
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features.banking_v2 import BankingFeatureResult


def _environment(samples: tuple[EvaluationSample, ...]) -> tuple[tuple[str, str], ...]:
    try:
        tzdata_version = version("tzdata")
    except PackageNotFoundError:
        tzdata_version = "not-installed"
    metadata = [
        ("python", platform.python_version()),
        ("implementation", platform.python_implementation()),
        ("tzdata_package", tzdata_version),
        ("tzdb_source", "system-or-package-not-proven"),
        ("platform", sys.platform),
    ]
    execution = samples[0].features.execution_config
    if isinstance(execution, FeatureExecutionConfigV2):
        metadata.extend((
            ("feature_tzdb_source", execution.tzdb_source),
            ("feature_tzdb_sha256", execution.tzdb_sha256 or "UNVERIFIED"),
            ("feature_tzdb_verified", str(execution.tzdb_verified)),
        ))
    return tuple(sorted(metadata))


def _fingerprint(samples: tuple[EvaluationSample, ...]) -> str:
    payload = [
        {
            "transaction": sample.transaction.model_dump(mode="json"),
            "features": sample.features.model_dump(mode="json"),
            "label": sample.label.model_dump(mode="json") if sample.label else None,
        }
        for sample in samples
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _decision_reasons(
    sample: EvaluationSample, cutoff: datetime, partition: str
) -> tuple[str, ...]:
    reasons = []
    if sample.transaction.effective_available_at > cutoff:
        reasons.append(f"transaction_unavailable_by_{partition}_cutoff")
    if sample.features.decision_cutoff > cutoff:
        reasons.append(f"decision_after_{partition}_cutoff")
    return tuple(reasons)


class TemporalSplitter:
    def __init__(
        self, config: TemporalEvaluationConfig, *,
        label_history: LabelHistoryStore | None = None,
        transaction_history: VersionedHistoricalStore | None = None,
        coverage_history: CoverageHistoryStore | None = None,
    ) -> None:
        self.config = config
        self.label_history = label_history
        self.transaction_history = transaction_history
        self.coverage_history = coverage_history
        if ((label_history is None) !=
            (config.label_observation_protocol_version == "1")):
            raise ValueError("Label observation protocol and history source mismatch")
        if ((transaction_history is None) !=
            (config.transaction_observation_protocol_version == "1")):
            raise ValueError("Transaction observation protocol and history source mismatch")
        if ((coverage_history is None) !=
            (config.coverage_observation_protocol_version == "1")):
            raise ValueError("Coverage observation protocol and history source mismatch")
        if (transaction_history is not None and transaction_history.coverage_history is not None
            and transaction_history.coverage_history is not coverage_history):
            raise ValueError("Evaluation coverage history differs from feature history")

    def split(self, samples: tuple[EvaluationSample, ...]) -> EvaluationManifest:
        config = self.config
        if not samples:
            raise ValueError("Empty evaluation dataset")
        ordered = tuple(sorted(samples, key=lambda sample: (
            sample.transaction.event_time, sample.transaction.bank_namespace,
            sample.transaction.transaction_id,
        )))
        identities = [sample.scoped_id for sample in ordered]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate tenant-scoped transaction identity")
        for sample in ordered:
            tx, features, label = sample.transaction, sample.features, sample.label
            if self.transaction_history is not None:
                observation = self.transaction_history.resolve_as_of(
                    tx.bank_namespace, tx.transaction_id, features.decision_cutoff
                )
                if observation is None or not isinstance(observation.transaction, type(tx)):
                    raise ValueError("Transaction observation unavailable at decision cutoff")
                source = observation.transaction.model_dump(exclude={"transaction_status"})
                current = tx.model_dump(exclude={"transaction_status"})
                if source != current:
                    raise ValueError("Transaction observation identity mismatch")
            if tx.schema_version != config.dataset_schema_version:
                raise ValueError("Dataset schema version mismatch")
            if isinstance(tx, BankingPostingV2):
                if (not isinstance(features, BankingFeatureResult)
                    or features.source_binding_id != config.source_binding_id
                    or features.source_feed != config.source_feed):
                    raise ValueError("Schema-2 source binding or feature provenance mismatch")
            if features.manifest_compatibility_key != (
                config.feature_set_id, config.feature_set_version,
                config.feature_execution_config_id,
            ):
                raise ValueError("Feature execution configuration mismatch")
            if label is not None and (
                label.target_definition != config.target_definition
                or label.dataset_provenance != config.dataset_provenance
            ):
                raise ValueError("Label target or provenance mismatch")
            if tx.event_time >= config.holdout_end_utc:
                raise ValueError("Event outside frozen evaluation horizon")

        times = tuple(sample.transaction.event_time for sample in ordered)
        holdout_partition = tuple(index for index, time in enumerate(times)
                                  if config.holdout_start_utc <= time < config.holdout_end_utc)
        if not holdout_partition:
            raise ValueError("Final out-of-time holdout is empty")
        excluded_holdout = tuple(ExclusionRecord(
            index=index, reasons=reasons
        ) for index in holdout_partition
            if (reasons := _decision_reasons(ordered[index], config.holdout_end_utc, "holdout")))
        excluded_holdout_indices = {item.index for item in excluded_holdout}
        holdout = tuple(index for index in holdout_partition
                        if index not in excluded_holdout_indices)
        if not holdout:
            raise ValueError("No holdout decisions available by holdout end")
        pre_holdout = tuple(index for index, time in enumerate(times)
                            if time < config.holdout_start_utc)
        if not pre_holdout:
            raise ValueError("No observations before final holdout")
        first = times[0]
        first_validation = first + timedelta(
            seconds=config.min_train_seconds + config.gap_seconds + config.purge_seconds
        )
        stride = timedelta(seconds=config.validation_seconds + config.embargo_seconds)
        prior_embargo: list[tuple[object, object]] = []
        folds: list[FoldManifest] = []
        for fold_number in range(1, config.folds + 1):
            validation_start = first_validation + (fold_number - 1) * stride
            validation_end = validation_start + timedelta(seconds=config.validation_seconds)
            if (
                validation_end + timedelta(seconds=config.embargo_seconds)
                > config.holdout_start_utc
            ):
                raise ValueError("Requested folds do not fit before the independent holdout")
            train_end = validation_start - timedelta(
                seconds=config.gap_seconds + config.purge_seconds
            )
            train_start = first if config.mode == "expanding" else max(
                first, train_end - timedelta(seconds=config.rolling_train_seconds)
            )
            train_candidates = tuple(index for index in pre_holdout
                if train_start <= times[index] < train_end
                and not any(start <= times[index] < end for start, end in prior_embargo))
            if not train_candidates:
                raise ValueError("Empty training partition")
            excluded_training = []
            for index in train_candidates:
                reasons = list(_decision_reasons(ordered[index], train_end, "train"))
                if self.label_history is None:
                    label = ordered[index].label
                else:
                    tx = ordered[index].transaction
                    label = self.label_history.evaluation_label_as_of(
                        tx.bank_namespace, tx.transaction_id, config.target_definition,
                        train_end,
                    )
                    if label is not None and label.dataset_provenance != config.dataset_provenance:
                        raise ValueError("As-of label provenance mismatch")
                    if label is not None and label.state_observed_at < tx.event_time:
                        raise ValueError("As-of label precedes transaction event")
                if label is None or not label.usable_at(train_end):
                    reasons.append("label_unavailable_by_train_cutoff")
                if reasons:
                    excluded_training.append(ExclusionRecord(index=index, reasons=tuple(reasons)))
            excluded_training = tuple(excluded_training)
            excluded_training_indices = {item.index for item in excluded_training}
            train = tuple(index for index in train_candidates
                          if index not in excluded_training_indices)
            excluded_labels = tuple(item.index for item in excluded_training
                if "label_unavailable_by_train_cutoff" in item.reasons)
            if not train:
                raise ValueError(
                    "No confirmed training labels or eligible observations by training cutoff"
                )
            validation_partition = tuple(index for index in pre_holdout
                if validation_start <= times[index] < validation_end)
            if not validation_partition:
                raise ValueError("Empty validation partition; fold count cannot be reduced")
            excluded_validation = tuple(ExclusionRecord(
                index=index, reasons=reasons
            ) for index in validation_partition
                if (reasons := _decision_reasons(ordered[index], validation_end, "validation")))
            excluded_validation_indices = {item.index for item in excluded_validation}
            validation = tuple(index for index in validation_partition
                               if index not in excluded_validation_indices)
            if not validation:
                raise ValueError("No validation decisions available by validation end")
            purge_start = validation_start - timedelta(
                seconds=config.gap_seconds + config.purge_seconds
            )
            gap_start = validation_start - timedelta(seconds=config.gap_seconds)
            purged = tuple(index for index in pre_holdout
                if purge_start <= times[index] < gap_start)
            gap = tuple(index for index in pre_holdout
                if gap_start <= times[index] < validation_start)
            embargo_end = validation_end + timedelta(seconds=config.embargo_seconds)
            embargo = tuple(index for index in pre_holdout
                if validation_end <= times[index] < embargo_end)
            cohorts = tuple(tuple(name for name in assign_cohorts(ordered[index],
                tuple(ordered[train_index] for train_index in train), train_end)
                if name in config.enabled_cohorts)
                for index in validation)
            counts, overlaps = summarize_cohorts(cohorts, config.enabled_cohorts)
            fold = FoldManifest(
                number=fold_number, train_start_utc=train_start, train_end_utc=train_end,
                validation_start_utc=validation_start, validation_end_utc=validation_end,
                train_indices=train, validation_indices=validation,
                train_candidate_indices=train_candidates,
                validation_partition_indices=validation_partition,
                excluded_training=excluded_training,
                excluded_validation=excluded_validation,
                purged_indices=purged, gap_indices=gap, embargo_indices=embargo,
                excluded_unavailable_label_indices=excluded_labels,
                cohort_counts=counts, cohort_overlaps=overlaps,
            )
            if set(train) & set(validation) or set(holdout) & (set(train) | set(validation)):
                raise RuntimeError("Partition contamination")
            folds.append(fold)
            prior_embargo.append((validation_end, embargo_end))
        fingerprints = tuple(sorted((name, store.identity) for name, store in (
            ("transaction", self.transaction_history),
            ("label", self.label_history),
            ("coverage", self.coverage_history),
        ) if store is not None))
        return EvaluationManifest(
            protocol_version=config.protocol_version, dataset_id=config.dataset_id,
            dataset_fingerprint=_fingerprint(ordered),
            dataset_schema_version=config.dataset_schema_version,
            dataset_provenance=config.dataset_provenance,
            feature_set_id=config.feature_set_id, feature_set_version=config.feature_set_version,
            feature_execution_config_id=config.feature_execution_config_id,
            source_binding_id=config.source_binding_id, source_feed=config.source_feed,
            evaluation_config_id=config.identity, target_definition=config.target_definition,
            label_policy=config.label_policy,
            transaction_observation_protocol_version=(
                config.transaction_observation_protocol_version
            ),
            label_observation_protocol_version=config.label_observation_protocol_version,
            coverage_observation_protocol_version=config.coverage_observation_protocol_version,
            observation_fingerprints=fingerprints, random_seed=config.random_seed,
            holdout_start_utc=config.holdout_start_utc,
            holdout_end_utc=config.holdout_end_utc, holdout_indices=holdout,
            holdout_partition_indices=holdout_partition, excluded_holdout=excluded_holdout,
            cohort_definition_version=("2" if config.dataset_schema_version == "2" else "1"),
            cohort_definitions=config.enabled_cohorts,
            environment=_environment(ordered), folds=tuple(folds),
        )
