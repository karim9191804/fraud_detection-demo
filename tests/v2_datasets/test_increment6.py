"""Synthetic-only public dataset and schema-2 evaluation regression checks."""

import csv
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.contracts.evaluation import EvaluationLabel, EvaluationSample, LabelState
from fraudguard.contracts.feature import FeatureExecutionConfigV2, FeatureResult, FeatureStatus
from fraudguard.contracts.label_history import LabelHistoryStore, LabelObservation, OutcomeState
from fraudguard.contracts.transaction import Direction, TransactionType
from fraudguard.contracts.transaction_v2 import BankingPostingV2
from fraudguard.datasets.manifest import DatasetManifest, sha256_file
from fraudguard.datasets.paysim import adapt_paysim_row, adapt_paysim_rows
from fraudguard.evaluation.cold_start import assign_cohorts, entity_disjoint_validation_indices
from fraudguard.evaluation.config import TemporalEvaluationConfig
from fraudguard.evaluation.temporal_split import TemporalSplitter
from fraudguard.feature_store.coverage_v2 import CoverageHistoryStore
from fraudguard.feature_store.versioned import VersionedHistoricalStore
from fraudguard.features.banking_v2 import BidirectionalFeatureEngine
from fraudguard.features.source_binding import SourceFeedBinding
from scripts.analyze_increment6_temporal import diagnose
from scripts.build_increment6_artifacts import DATASETS, WEIGHTS
from scripts.profile_increment6_data import SCHEMAS, profile

START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
HASH = "a" * 64


def paysim_row(**changes: str) -> dict[str, str]:
    row = {
        "step": "1", "type": "TRANSFER", "amount": "100.01",
        "nameOrig": "C1", "oldbalanceOrg": "200.01", "newbalanceOrig": "100.00",
        "nameDest": "C2", "oldbalanceDest": "0", "newbalanceDest": "100.01",
        "isFraud": "0", "isFlaggedFraud": "0",
    }
    row.update(changes)
    return row


def test_restricted_paysim_mapping_preserves_source_semantics():
    result = adapt_paysim_row(paysim_row(), dataset_id="paysim-v2",
                              source_file_sha256=HASH, row_number=2)
    assert str(result.observation.amount) == "100.01"
    assert result.observation.step == 1 and result.scoped_id == ("paysim-v2", HASH, 2)
    assert not hasattr(result.observation, "event_time")
    assert not hasattr(result.observation, "currency")
    assert not hasattr(result.observation, "source_fraud_label")
    assert adapt_paysim_row(paysim_row(), dataset_id="other", source_file_sha256=HASH,
                            row_number=2).scoped_id != result.scoped_id
    for bad in (paysim_row(amount="NaN"), paysim_row(amount="Infinity"),
                paysim_row(amount="-1"), paysim_row(step="0"),
                paysim_row(step="2026-01-01"), paysim_row(type="UNKNOWN")):
        with pytest.raises(ValueError):
            adapt_paysim_row(bad, dataset_id="paysim-v2",
                             source_file_sha256=HASH, row_number=2)
    missing = paysim_row()
    del missing["nameDest"]
    with pytest.raises(ValueError, match="header"):
        adapt_paysim_row(missing, dataset_id="paysim-v2",
                         source_file_sha256=HASH, row_number=2)


def test_paysim_order_and_duplicate_policy():
    with pytest.raises(ValueError, match="backward"):
        adapt_paysim_rows(((2, paysim_row(step="2")), (3, paysim_row(step="1"))),
                          dataset_id="paysim", source_file_sha256=HASH)
    with pytest.raises(ValueError, match="Duplicate"):
        adapt_paysim_rows(((2, paysim_row()), (3, paysim_row())),
                          dataset_id="paysim", source_file_sha256=HASH)
    with pytest.raises(ValueError, match="Duplicate"):
        adapt_paysim_rows(((2, paysim_row()), (2, paysim_row(step="2"))),
                          dataset_id="paysim", source_file_sha256=HASH)


def test_manifest_gate_and_measured_file_fingerprint(tmp_path: Path):
    file = tmp_path / "sample.csv"
    file.write_bytes(b"a,b\n1,2\n")
    measured = sha256_file(file)
    assert measured == sha256_file(file)
    file.write_bytes(b"a,b\n1,3\n")
    assert sha256_file(file) != measured
    payload = {
        "dataset_id": "paysim-v2", "kaggle_ref": "ealaxi/paysim1", "kaggle_version": 2,
        "original_source_url": "https://example.org/publisher", "license_name": "CC BY-SA 4.0",
        "contract": "RESTRICTED", "mapping_version": "1", "mapping_config_id": HASH,
        "evaluation_protocol": "RELATIVE_STEP_ONLY", "target_definition": "isFraud",
        "limitations": ("no absolute time",),
    }
    manifest = DatasetManifest(**payload)
    assert manifest.identity == DatasetManifest(**payload).identity
    for changes in ({"kaggle_version": 0}, {"mapping_config_id": "bad"},
                    {"access_status": "FILES_VERIFIED"},
                    {"file_sha256": {"sample.csv": measured}}):
        with pytest.raises(ValidationError):
            DatasetManifest(**{**payload, **changes})
    verified = DatasetManifest(**{**payload, "access_status": "FILES_VERIFIED",
                                  "file_sha256": {"sample.csv": measured}})
    assert verified.identity != manifest.identity


def test_selected_metadata_manifests_and_complete_feature_matrix():
    root = Path(__file__).parents[2]
    manifests = sorted((root / "configs/datasets/manifests").glob("*.json"))
    assert len(manifests) == 4
    for path in manifests:
        manifest = DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
        profile_path = root / "docs/DATASET_PROFILES" / f"{manifest.dataset_id}.json"
        if profile_path.exists():
            measured = json.loads(profile_path.read_text(encoding="utf-8"))
            assert manifest.access_status == "FILES_VERIFIED"
            assert manifest.file_sha256 == {
                measured["file_name"]: measured["file_sha256"]
            }
        else:
            assert manifest.access_status == "METADATA_ONLY"
            assert manifest.file_sha256 == {}
        mapping = next(item for item in (root / "configs/datasets").glob("*.v1.json")
                       if json.loads(item.read_text(encoding="utf-8"))["dataset_id"]
                       == manifest.dataset_id)
        assert hashlib.sha256(mapping.read_bytes()).hexdigest() == manifest.mapping_config_id
    with (root / "docs/DATASET_FEATURE_COMPATIBILITY_MATRIX.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7 * (24 + 27)
    assert {row["compatibility_status"] for row in rows} <= {
        "DIRECT", "DERIVABLE", "PARTIAL", "UNAVAILABLE", "UNVERIFIED"
    }
    assert all(row["required_source_fields"] and row["actual_available_fields_and_evidence"]
               and row["temporal_availability"] and row["currency_semantics"]
               for row in rows)
    assert all(row["compatibility_status"] != "DIRECT" for row in rows)
    with (root / "docs/DATASET_COMPARISON_MATRIX.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        comparison = list(csv.DictReader(stream))
    assert sum(WEIGHTS) == 100
    assert len(comparison) == len(DATASETS) == 7
    for item in comparison:
        assert item["blocking_gate"] and item["evidence_level"]
        assert 0 <= float(item["weighted_0_5"]) <= 5


def test_streaming_profile_measures_rows_duplicates_labels_and_is_repeatable(tmp_path: Path):
    source = tmp_path / "synthetic_paysim.csv"
    output = tmp_path / "profile.json"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SCHEMAS["paysim-v2"]["header"])
        writer.writerow(tuple(paysim_row()[key] for key in SCHEMAS["paysim-v2"]["header"]))
        writer.writerow(tuple(paysim_row()[key] for key in SCHEMAS["paysim-v2"]["header"]))
        writer.writerow(tuple(paysim_row(step="2", isFraud="1")[key]
                              for key in SCHEMAS["paysim-v2"]["header"]))
    first = profile("paysim-v2", source, output)
    assert first["rows"] == 3
    assert first["duplicate_identical_rows"] == 1
    assert first["label_counts"] == {"0": 2, "1": 1}
    assert first["time_bins"]["1"] == {
        "rows": 2, "source_positive": 0, "source_negative": 2,
        "invalid_label": 0, "invalid_amount": 0,
        "eligible_positive": 0, "eligible_negative": 2,
    }
    assert first["time_bins"]["2"]["eligible_positive"] == 1
    assert first == profile("paysim-v2", source, output)
    assert first["file_sha256"] == sha256_file(source)
    assert diagnose(first)["five_fold_class_support"] == "UNVERIFIED"


def test_invalid_labels_and_amounts_cannot_establish_negative_support(tmp_path: Path):
    source = tmp_path / "invalid_paysim.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = SCHEMAS["paysim-v2"]["header"]
        writer.writerow(fields)
        for step in range(1, 15):
            for changes in ({"isFraud": "1"}, {"isFraud": "unknown"},
                            {"isFraud": "0", "amount": "NaN"}):
                writer.writerow(tuple(paysim_row(step=str(step), **changes)[key]
                                      for key in fields))
        writer.writerow(tuple(paysim_row(step="bad", isFraud="0")[key]
                              for key in fields))
    measured = profile("paysim-v2", source, tmp_path / "profile.json")
    assert measured["label_counts"] == {"1": 14, "0": 15}
    assert measured["invalid_label_rows"] == 14
    assert measured["invalid_time_rows"] == 1
    assert measured["invalid_amount_rows"] == 14
    assert measured["time_bins"]["1"]["source_negative"] == 1
    assert measured["time_bins"]["1"]["eligible_negative"] == 0
    diagnostic = diagnose(measured)
    assert diagnostic["five_fold_class_support"] == "NOT_OBSERVED"
    assert diagnostic["folds"][0]["validation"]["negative"] == 0
    assert diagnostic["excluded_reason_counts"] == {
        "invalid_timestamp": 1, "invalid_label": 14, "invalid_amount": 14,
    }
    with pytest.raises(ValueError, match="explicit temporal support bin"):
        diagnose({**measured, "time_bins": {"1": [3, 1]}})


def test_streaming_ibm_profile_flags_bad_time_and_amount(tmp_path: Path):
    source = tmp_path / "HI-Small_Trans.csv"
    output = tmp_path / "ibm.json"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SCHEMAS["ibm-aml-hi-small-v8"]["header"])
        writer.writerow(("2022/09/01 00:00", "1", "A", "2", "B", "10.00",
                         "Swiss Franc", "10.00", "Swiss Franc", "Wire", "1"))
        writer.writerow(("invalid-time", "1", "A", "2", "B", "NaN",
                         "Swiss Franc", "10.00", "Swiss Franc", "Wire", "0"))
        writer.writerow(("2022/08/31 23:59", "1", "A", "2", "B", "1.00",
                         "Swiss Franc", "1.00", "Swiss Franc", "Wire", "0"))
    result = profile("ibm-aml-hi-small-v8", source, output)
    assert result["rows"] == 3
    assert result["invalid_time_rows"] == 1
    assert result["invalid_amount_rows"] == 1
    assert result["currency_counts"]["Swiss Franc"] == 6
    assert result["source_order_decreases"] == 1


def test_measured_temporal_windows_preserve_final_holdout():
    root = Path(__file__).parents[2]
    summary = json.loads((root / "docs/DATASET_TEMPORAL_PROFILE_SUMMARY.json")
                         .read_text(encoding="utf-8"))
    for dataset_id, result in summary.items():
        profile = json.loads((root / "docs/DATASET_PROFILES" / f"{dataset_id}.json")
                             .read_text(encoding="utf-8"))
        assert result == diagnose(profile)
        assert result["source_order_decreases"] == profile["source_order_decreases"]
        assert len(result["folds"]) == 5
        assert result["five_fold_class_support"] == "OBSERVED"
        assert result["bank_grade_as_of_eligibility"].startswith("UNVERIFIED")
        assert result["folds"][-1]["validation"]["last_bin"] < result["holdout"]["first_bin"]
        assert result["folds"][0]["train"]["rows"] > 0


def schema2_samples(*, delay_day: int | None = None,
                    tenant: str = "synthetic-bank") -> tuple[EvaluationSample, ...]:
    store = VersionedHistoricalStore(CoverageHistoryStore(), "synthetic-feed")
    binding = SourceFeedBinding(
        bank_namespace=tenant, source_feed="synthetic-feed",
        observation_source_ids=("synthetic-observations",),
        coverage_source_ids=("synthetic-certifier",),
        revision_id="v1", available_at=START, provenance="synthetic-test",
        status="SYNTHETIC_VERIFIED",
    )
    engine = BidirectionalFeatureEngine(
        store, source_feed="synthetic-feed", source_binding=binding,
        execution_config=FeatureExecutionConfigV2.from_runtime("UTC"),
    )
    samples = []
    for day in range(11):
        event = START + day * DAY
        tx = BankingPostingV2(
            bank_namespace=tenant, transaction_id=f"posting-{day}",
            transaction_type=TransactionType.TRANSFER, direction=Direction.DEBIT,
            amount="-10",
            currency="CHF", impacted_account_token="account-a" if day < 5 else "account-b",
            counterparty_account_token=f"counterparty-{day}",
            event_time=event, ingested_at=event,
        )
        observed = event + (timedelta(days=delay_day) if day == 0 and delay_day is not None
                            else timedelta(hours=1))
        label = EvaluationLabel(
            bank_namespace=tenant, transaction_id=tx.transaction_id,
            target_definition="synthetic_fraud", state=LabelState.CONFIRMED,
            value=day % 2 == 0, state_observed_at=observed, available_at=observed,
            dataset_provenance="synthetic-schema2",
        )
        samples.append(EvaluationSample(tx, engine.compute(tx, event), label))
    return tuple(samples)


def schema2_config(samples: tuple[EvaluationSample, ...]) -> TemporalEvaluationConfig:
    feature = samples[0].features
    return TemporalEvaluationConfig(
        protocol_version="2", dataset_id="synthetic-schema2",
        dataset_provenance="synthetic-schema2", dataset_schema_version="2",
        feature_set_id=feature.feature_set_id, feature_set_version=feature.feature_set_version,
        feature_execution_config_id=feature.execution_config_id,
        source_binding_id=feature.source_binding_id, source_feed=feature.source_feed,
        target_definition="synthetic_fraud", folds=5,
        min_train_seconds=2 * 86400, validation_seconds=86400,
        holdout_start_utc=START + 9 * DAY, holdout_end_utc=START + 12 * DAY,
    )


def test_schema2_temporal_folds_cold_start_and_holdout():
    samples = schema2_samples()
    config = schema2_config(samples)
    assert "CONFLICTING_HISTORICAL_COVERAGE" in config.enabled_cohorts
    assert "UNCERTIFIED_HISTORICAL_COVERAGE" in config.enabled_cohorts
    manifest = TemporalSplitter(config).split(samples)
    assert len(manifest.folds) == 5 and manifest.holdout_indices == (9, 10)
    assert manifest.cohort_definition_version == "2"
    assert manifest.source_binding_id == samples[0].features.source_binding_id
    assert manifest.source_feed == "synthetic-feed"
    assert all(set(fold.train_indices).isdisjoint(manifest.holdout_indices)
               for fold in manifest.folds)
    cohorts = assign_cohorts(samples[5], samples[:2], START + 2 * DAY)
    assert "MISSING_CUSTOMER_IDENTIFIER" in cohorts
    assert "UNSEEN_ACCOUNT_IN_TRAINING" in cohorts
    assert "BANK_NEWNESS_UNVERIFIED" in cohorts
    assert entity_disjoint_validation_indices(manifest.folds[3], samples,
                                               "customer") == ()


@pytest.mark.parametrize(("state", "reasons", "expected"), (
    ("PARTIAL", ("COVERAGE_PARTIAL",), "LIMITED_HISTORICAL_COVERAGE"),
    ("MISSING", ("COVERAGE_MISSING",), "MISSING_HISTORICAL_COVERAGE"),
    ("CONFLICTING", ("COVERAGE_CONFLICTING",), "CONFLICTING_HISTORICAL_COVERAGE"),
    ("UNCERTIFIED", ("COVERAGE_UNCERTIFIED",), "UNCERTIFIED_HISTORICAL_COVERAGE"),
    ("CERTIFIED_COMPLETE", (), "CERTIFIED_COMPLETE_HISTORY_30D"),
    ("CERTIFIED_EMPTY", (), "CERTIFIED_EMPTY_HISTORY_30D"),
    ("CERTIFIED_COMPLETE", ("UNBOUND_SOURCE_OBSERVATION",),
     "UNCERTIFIED_HISTORICAL_COVERAGE"),
))
def test_schema2_cold_start_preserves_coverage_state(state, reasons, expected):
    samples = schema2_samples()
    target = samples[5]
    features = tuple(
        value.model_copy(update={"status": FeatureStatus.AVAILABLE,
                                 "value": 0 if state == "CERTIFIED_EMPTY" else 1})
        if state in {"CERTIFIED_EMPTY", "CERTIFIED_COMPLETE"} and value.feature_id in {
            "incoming_posting_count_30d", "outgoing_posting_count_30d"
        } else value for value in target.features.features
    )
    result = target.features.model_copy(update={
        "coverage_state": state, "history_unavailable_reasons": reasons,
        "features": features,
    })
    cohorts = assign_cohorts(EvaluationSample(target.transaction, result, target.label),
                             samples[:2], START + 2 * DAY)
    coverage_cohorts = {
        "LIMITED_HISTORICAL_COVERAGE", "MISSING_HISTORICAL_COVERAGE",
        "CONFLICTING_HISTORICAL_COVERAGE", "UNCERTIFIED_HISTORICAL_COVERAGE",
        "CERTIFIED_COMPLETE_HISTORY_30D", "CERTIFIED_EMPTY_HISTORY_30D",
    }
    assert coverage_cohorts.intersection(cohorts) == {expected}
    assert "MISSING_CUSTOMER_IDENTIFIER" in cohorts


def test_schema2_certified_empty_requires_usable_zero_counts():
    samples = schema2_samples()
    target = samples[5]
    result = target.features.model_copy(update={
        "coverage_state": "CERTIFIED_EMPTY", "history_unavailable_reasons": (),
    })
    cohorts = assign_cohorts(EvaluationSample(target.transaction, result, target.label),
                             samples[:2], START + 2 * DAY)
    assert "CONFLICTING_HISTORICAL_COVERAGE" in cohorts
    assert "CERTIFIED_EMPTY_HISTORY_30D" not in cohorts


def test_schema2_delay_provenance_and_decision_leakage():
    samples = schema2_samples(delay_day=4)
    manifest = TemporalSplitter(schema2_config(samples)).split(samples)
    assert "label_unavailable_by_train_cutoff" in manifest.folds[0].excluded_training[0].reasons
    changed = list(samples)
    changed[2] = EvaluationSample(
        samples[2].transaction,
        samples[2].features.model_copy(update={"source_binding_id": "b" * 64}),
        samples[2].label,
    )
    with pytest.raises(ValueError, match="source binding"):
        TemporalSplitter(schema2_config(samples)).split(tuple(changed))
    changed[2] = EvaluationSample(
        samples[2].transaction,
        samples[2].features.model_copy(update={"decision_cutoff": START + 4 * DAY}),
        samples[2].label,
    )
    with pytest.raises(ValueError, match="No validation decisions available"):
        TemporalSplitter(schema2_config(samples)).split(tuple(changed))


def test_schema2_tenant_and_feature_contract_isolation():
    samples = schema2_samples()
    foreign = schema2_samples(tenant="another-synthetic-bank")
    changed = (*samples[:3], foreign[3], *samples[4:])
    with pytest.raises(ValueError, match="source binding"):
        TemporalSplitter(schema2_config(samples)).split(changed)
    generic = FeatureResult.model_validate(samples[0].features.model_dump(exclude={
        "source_feed", "source_binding_id", "coverage_state",
        "coverage_assertion_revisions", "coverage_evidence_id",
        "history_unavailable_reasons",
    }))
    with pytest.raises(ValueError, match="Posting evaluation"):
        EvaluationSample(samples[0].transaction, generic, samples[0].label)


def test_schema2_label_history_is_resolved_at_each_training_cutoff():
    samples = schema2_samples(delay_day=4)
    history = LabelHistoryStore()
    for sample in samples:
        label = sample.label
        history.ingest(LabelObservation(
            bank_namespace=label.bank_namespace, transaction_id=label.transaction_id,
            target_definition=label.target_definition, revision_id="confirmation",
            state=(OutcomeState.CONFIRMED_FRAUD if label.value else
                   OutcomeState.CONFIRMED_LEGITIMATE),
            observed_at=label.state_observed_at, ingested_at=label.available_at,
            available_at=label.available_at, source_id="synthetic-outcomes",
            source_snapshot="synthetic-v1", dataset_provenance=label.dataset_provenance,
        ))
    base = schema2_config(samples).model_dump()
    config = TemporalEvaluationConfig.model_validate({
        **base, "label_observation_protocol_version": "2",
    })
    manifest = TemporalSplitter(config, label_history=history).split(samples)
    assert "label_unavailable_by_train_cutoff" in manifest.folds[0].excluded_training[0].reasons
    assert 0 in manifest.folds[3].train_indices
    assert ("label", history.identity) in manifest.observation_fingerprints
