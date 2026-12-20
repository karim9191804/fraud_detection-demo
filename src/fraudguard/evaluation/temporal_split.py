"""Deterministic forward temporal folds and an independent frozen holdout."""

import hashlib
import json
import platform
import sys
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version

from fraudguard.contracts.evaluation import EvaluationSample
from fraudguard.evaluation.cold_start import assign_cohorts, summarize_cohorts
from fraudguard.evaluation.config import TemporalEvaluationConfig
from fraudguard.evaluation.manifests import EvaluationManifest, FoldManifest


def _environment() -> tuple[tuple[str, str], ...]:
    try:
        tzdata_version = version("tzdata")
    except PackageNotFoundError:
        tzdata_version = "not-installed"
    return tuple(sorted((
        ("python", platform.python_version()),
        ("implementation", platform.python_implementation()),
        ("tzdata_package", tzdata_version),
        ("tzdb_source", "system-or-package-not-proven"),
        ("platform", sys.platform),
    )))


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


class TemporalSplitter:
    def __init__(self, config: TemporalEvaluationConfig) -> None:
        self.config = config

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
            if tx.schema_version != config.dataset_schema_version:
                raise ValueError("Dataset schema version mismatch")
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
        holdout = tuple(index for index, time in enumerate(times)
                        if config.holdout_start_utc <= time < config.holdout_end_utc)
        if not holdout:
            raise ValueError("Final out-of-time holdout is empty")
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
            train = tuple(index for index in train_candidates
                if ordered[index].label is not None
                and ordered[index].label.usable_at(train_end))
            excluded = tuple(index for index in train_candidates if index not in train)
            if not train:
                raise ValueError("No confirmed training labels available by training cutoff")
            validation = tuple(index for index in pre_holdout
                if validation_start <= times[index] < validation_end)
            if not validation:
                raise ValueError("Empty validation partition; fold count cannot be reduced")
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
                purged_indices=purged, gap_indices=gap, embargo_indices=embargo,
                excluded_unavailable_label_indices=excluded,
                cohort_counts=counts, cohort_overlaps=overlaps,
            )
            if set(train) & set(validation) or set(holdout) & (set(train) | set(validation)):
                raise RuntimeError("Partition contamination")
            folds.append(fold)
            prior_embargo.append((validation_end, embargo_end))
        return EvaluationManifest(
            protocol_version=config.protocol_version, dataset_id=config.dataset_id,
            dataset_fingerprint=_fingerprint(ordered),
            dataset_schema_version=config.dataset_schema_version,
            dataset_provenance=config.dataset_provenance,
            feature_set_id=config.feature_set_id, feature_set_version=config.feature_set_version,
            feature_execution_config_id=config.feature_execution_config_id,
            evaluation_config_id=config.identity, target_definition=config.target_definition,
            label_policy=config.label_policy, random_seed=config.random_seed,
            holdout_start_utc=config.holdout_start_utc,
            holdout_end_utc=config.holdout_end_utc, holdout_indices=holdout,
            cohort_definition_version="1", cohort_definitions=config.enabled_cohorts,
            environment=_environment(), folds=tuple(folds),
        )
