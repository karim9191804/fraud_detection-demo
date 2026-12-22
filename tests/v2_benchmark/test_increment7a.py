"""Synthetic-only Increment 7A benchmark and readiness regression checks."""

import csv
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from fraudguard.benchmark.cold_start import benchmark_cohorts
from fraudguard.benchmark.contracts import (
    HEADERS,
    BenchmarkRecord,
    ExcludedRow,
    adapt_row,
    adapt_rows,
    iter_adapt_rows,
)
from fraudguard.benchmark.features import (
    FEATURE_SETS,
    REGISTRY,
    build_feature_rows,
    extract_features,
)
from fraudguard.benchmark.manifest import CandidateModelManifest, SearchPlan
from fraudguard.benchmark.metrics import (
    evaluate_binary,
    evaluate_cohorts,
    summarize_fold_stability,
    wilson_recall_interval,
)
from fraudguard.benchmark.models import BenchmarkModel, ModelConfig
from fraudguard.benchmark.preprocessing import (
    PreprocessConfig,
    fit_for_fold,
    select_training_rows,
)
from fraudguard.benchmark.temporal import BenchmarkFold, BenchmarkSplitConfig, split_benchmark
from fraudguard.datasets.manifest import DatasetManifest, sha256_file
from scripts.build_increment7a_registry import FIELDS

ROOT = Path(__file__).parents[2]
HASH = "a" * 64


def paysim(step: int, label: int = 0, *, origin: str = "C1",
           destination: str = "C2") -> tuple[str, ...]:
    return (str(step), "TRANSFER", "10.00", origin, "100", "90", destination,
            "0", "10", str(label), "0")


def ulb(time: str = "1", label: str = "0") -> tuple[str, ...]:
    return (time, *("-0.1" for _ in range(28)), "10", label)


def ibm(time: str = "2022/09/01 00:00", label: str = "0") -> tuple[str, ...]:
    return (time, "1", "A", "2", "B", "10", "Swiss Franc", "10",
            "Swiss Franc", "Wire", label)


def record(step: int, label: int = 0, *, row: int = 2, origin: str = "C1"):
    return adapt_row("paysim-v2", HEADERS["paysim-v2"], paysim(
        step, label, origin=origin
    ), HASH, row)


def test_restricted_adapters_preserve_source_semantics_and_exclusions():
    valid = record(1)
    assert valid.identity == ("paysim-v2", HASH, 2)
    assert set(dict(valid.predictors)) == {"amount", "transaction_type"}
    assert "isFlaggedFraud" not in dict(valid.predictors)
    assert "oldbalanceOrg" not in dict(valid.predictors)
    assert not hasattr(valid, "event_time")
    with pytest.raises(ValueError, match="identity or label"):
        BenchmarkRecord("paysim-v2", HASH, 2, "1", 1, 2, valid.predictors,
                        valid.grouping_ids)
    with pytest.raises(ValueError, match="rule signal"):
        BenchmarkRecord("paysim-v2", HASH, 2, "1", 1, 0,
                        (("isFlaggedFraud", Decimal(1)),), valid.grouping_ids)
    rows = (paysim(1), paysim(2, 1), (*paysim(3)[:-2], "unknown", "0"),
            ("bad", *paysim(4)[1:]))
    accepted, excluded = adapt_rows("paysim-v2", HEADERS["paysim-v2"], rows, HASH)
    assert tuple(item.source_row for item in accepted) == (2, 3)
    assert tuple(item.reason for item in excluded) == ("INVALID_LABEL",
                                                       "INVALID_SOURCE_TIME")
    streamed = tuple(iter_adapt_rows("paysim-v2", HEADERS["paysim-v2"],
                                     iter(rows), HASH))
    assert sum(isinstance(item, BenchmarkRecord) for item in streamed) == 2
    with pytest.raises(ValueError, match="UNVERIFIED_DATASET_HEADER"):
        adapt_rows("paysim-v2", ("bad",), rows, HASH)


def test_ulb_is_anonymous_and_ibm_remains_a_source_transfer():
    card = adapt_row("ulb-creditcard-v3", HEADERS["ulb-creditcard-v3"],
                     ulb(), HASH, 2)
    assert card.grouping_ids == ()
    assert card.time_bin == Decimal("1")
    assert len(card.predictors) == 29
    assert benchmark_cohorts(card, ()) == ("ACCOUNT_CUSTOMER_COLD_START_UNSUPPORTED",)
    transfer = adapt_row("ibm-aml-hi-small-v8", HEADERS["ibm-aml-hi-small-v8"],
                         ibm(), HASH, 2)
    assert transfer.grouping_ids == ("1:A", "2:B")
    assert transfer.time_bin == "2022-09-01T00:00"
    assert dict(transfer.predictors)["receiving_currency"] == "Swiss Franc"
    assert not hasattr(transfer, "posting_legs")
    with pytest.raises(ValueError, match="INVALID_NUMERIC"):
        adapt_row("ulb-creditcard-v3", HEADERS["ulb-creditcard-v3"],
                  ulb(time="NaN"), HASH, 3)


def synthetic_records():
    return tuple(record(step, label, row=2 + (step - 1) * 2 + label,
                        origin=f"C{step}")
                 for step in range(1, 9) for label in (0, 1))


def test_five_folds_equal_steps_gap_rolling_and_holdout():
    items = synthetic_records()
    config = BenchmarkSplitConfig("paysim-v2", folds=5, min_train_bins=2,
                                  validation_bins=1, holdout_bins=1)
    manifest = split_benchmark(tuple(reversed(items)), (), config)
    assert len(manifest.folds) == 5
    assert manifest.holdout_rows == (16, 17)
    assert manifest.folds[0].train_rows == (2, 3, 4, 5)
    assert manifest.folds[0].validation_rows == (6, 7)
    assert not set(manifest.holdout_rows).intersection(
        row for fold in manifest.folds for row in (*fold.train_rows, *fold.validation_rows)
    )
    assert manifest == split_benchmark(items, (), config)
    rolling = BenchmarkSplitConfig("paysim-v2", mode="rolling", folds=2,
                                    min_train_bins=2, rolling_train_bins=2,
                                    validation_bins=1, gap_bins=1, holdout_bins=1)
    result = split_benchmark(items, (), rolling)
    assert len(result.folds[0].gap_bins) == 1
    assert len(result.folds[1].train_rows) == 4
    with pytest.raises(ValueError, match="do not fit"):
        split_benchmark(items, (), BenchmarkSplitConfig("paysim-v2", folds=6,
                                                        min_train_bins=2, holdout_bins=1))
    with pytest.raises(ValueError, match="Invalid benchmark split"):
        BenchmarkSplitConfig("paysim-v2", mode="unordered")


def test_invalid_exclusions_single_class_and_history_leakage_guards():
    items = synthetic_records()
    accepted, excluded = adapt_rows("paysim-v2", HEADERS["paysim-v2"],
                                    (paysim(1), (*paysim(2)[:-2], "?", "0")), HASH)
    assert len(accepted) == len(excluded) == 1
    recorded_exclusion = ExcludedRow(excluded[0].dataset_id, HASH, 20,
                                     excluded[0].reason)
    manifest = split_benchmark(items, (recorded_exclusion,), BenchmarkSplitConfig(
        "paysim-v2", min_train_bins=2, holdout_bins=1
    ))
    assert manifest.excluded_rows[0].reason == "INVALID_LABEL"
    with pytest.raises(ValueError, match="lacks both"):
        split_benchmark(items[::2], (), BenchmarkSplitConfig("paysim-v2"))
    with pytest.raises(ValueError, match="strictly earlier"):
        benchmark_cohorts(items[2], (items[4],))
    with pytest.raises(ValueError, match="strictly earlier"):
        extract_features(items[0], (items[2],))


def test_feature_registry_prior_only_parity_and_cold_start():
    items = (record(1, row=2), record(2, row=3), record(2, row=4),
             record(3, row=5))
    built = build_feature_rows(items)
    assert dict(built[1])["prior_origin_count"] == Decimal(1)
    assert dict(built[2])["prior_origin_count"] == Decimal(1)
    assert dict(built[3])["prior_origin_count"] == Decimal(3)
    assert built == build_feature_rows(items)
    assert "ACCOUNT_KNOWN_IN_TRAINING" in benchmark_cohorts(items[3], items[:2])
    assert "OBSERVABLE_HISTORY_LIMITED" in benchmark_cohorts(items[3], items[:2])
    assert "OBSERVABLE_HISTORY_MISSING" in benchmark_cohorts(items[0], ())
    assert {spec.dataset_id for spec in REGISTRY} == set(FEATURE_SETS)
    with (ROOT / "docs/BENCHMARK_FEATURESET_REGISTRY.csv").open(encoding="utf-8",
                                                                   newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(REGISTRY)
    assert tuple(rows[0]) == FIELDS


def test_training_only_preprocessing_and_unseen_categories():
    items = synthetic_records()
    fold = split_benchmark(items, (), BenchmarkSplitConfig(
        "paysim-v2", min_train_bins=2, holdout_bins=1
    )).folds[0]
    features = {item.source_row: (("amount", Decimal("10")),
                                  ("transaction_type", "TRANSFER")) for item in items}
    for row in fold.validation_rows:
        features[row] = (("amount", Decimal("999")), ("transaction_type", "NEW"))
    fitted = fit_for_fold(fold, features, PreprocessConfig(numeric_scaling="standard"))
    assert fitted.training_rows == fold.train_rows
    assert fitted.feature_names == ("amount", "transaction_type=TRANSFER")
    assert fitted.transform(features[fold.validation_rows[0]])[-1] == 0.0
    assert fitted.numeric[0][1] == 10.0
    with pytest.raises(ValueError, match="Unsupported"):
        PreprocessConfig(training_only_resampling="random_oversample")
    imbalanced = BenchmarkFold(1, (2, 3, 4, 5), (6, 7), 2, 3, 3, ())
    policy = PreprocessConfig(training_only_resampling="deterministic_undersample",
                              max_negative_to_positive=1)
    labels = {2: 0, 3: 0, 4: 0, 5: 1, 6: 1, 7: 0}
    selected = select_training_rows(imbalanced, labels, policy, seed=17)
    assert len(selected) == 2 and 5 in selected
    assert set(selected) <= set(imbalanced.train_rows)
    assert selected == select_training_rows(imbalanced, labels, policy, seed=17)


def test_interleaved_transformed_feature_order_matches_names_and_metadata():
    fold = BenchmarkFold(1, (2, 3), (4,), 2, 3, 3, ())
    row = (("amount", Decimal("10")), ("transaction_type", "TRANSFER"),
           ("prior_origin_count", Decimal("3")),
           ("prior_destination_count", Decimal("7")))
    fitted = fit_for_fold(fold, {2: row, 3: row, 4: row}, PreprocessConfig())
    expected_names = ("amount", "transaction_type=TRANSFER",
                      "prior_origin_count", "prior_destination_count")
    assert fitted.feature_names == expected_names
    assert fitted.transform(row) == (10.0, 1.0, 3.0, 7.0)
    assert fitted.artifact_metadata() == {
        "transformed_feature_names": expected_names,
        "transformed_feature_count": 4,
    }
    assert dict(zip(fitted.feature_names, fitted.transform(row), strict=True)) == {
        "amount": 10.0, "transaction_type=TRANSFER": 1.0,
        "prior_origin_count": 3.0, "prior_destination_count": 7.0,
    }


def test_selected_interleaved_columns_multiple_and_unknown_categories():
    fold = BenchmarkFold(1, (2, 3), (4, 5), 2, 3, 3, ())
    def row(amount: str, kind: str, count: str):
        return (("amount", Decimal(amount)), ("transaction_type", kind),
                ("prior_origin_count", Decimal("3")),
                ("prior_destination_count", Decimal(count)))

    features = {2: row("10", "TRANSFER", "7"),
                3: row("20", "CASH_OUT", "7"),
                4: row("20", "TRANSFER", "999"),
                5: row("20", "UNSEEN", "999")}
    selected = PreprocessConfig(
        numeric_scaling="standard",
        selected_features=("prior_destination_count", "transaction_type", "amount"),
    )
    fitted = fit_for_fold(fold, features, selected)
    assert fitted.feature_names == (
        "prior_destination_count", "transaction_type=CASH_OUT",
        "transaction_type=TRANSFER", "amount",
    )
    assert fitted.transform(features[4]) == (992.0, 0.0, 1.0, 1.0)
    assert fitted.transform(features[5]) == (992.0, 0.0, 0.0, 1.0)
    assert fitted.artifact_metadata()["transformed_feature_names"] == fitted.feature_names
    assert fitted.numeric == (("prior_destination_count", 7.0, 7.0, 1.0),
                              ("amount", 15.0, 15.0, 5.0))


def test_model_configuration_and_fit_gate():
    files = sorted((ROOT / "configs/benchmark/models").glob("*.json"))
    assert len(files) == 5
    assert {ModelConfig.model_validate_json(path.read_text(encoding="utf-8")).model_name
            for path in files} == {"logistic_regression", "random_forest", "xgboost",
                                  "lightgbm", "catboost"}
    for name in ("logistic_regression", "random_forest", "xgboost", "lightgbm",
                 "catboost"):
        model = BenchmarkModel(ModelConfig(model_name=name))
        assert model.artifact_metadata()["ready_for_production"] is False
        with pytest.raises(PermissionError, match="disabled"):
            model.fit(((0.0,), (1.0,)), (0, 1))
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(((0.0,),))
    with pytest.raises(ValidationError):
        ModelConfig(model_name="unknown")
    with pytest.raises(ValidationError):
        ModelConfig(hyperparameters={"future_leakage": 1})
    with pytest.raises(ValidationError):
        ModelConfig(model_name="random_forest", hyperparameters={"n_estimators": 1.5})
    assert ModelConfig(class_weight="balanced").class_weight == "balanced"
    with pytest.raises(ValidationError):
        ModelConfig(model_name="xgboost", class_weight="balanced")


def test_synthetic_only_model_interface_without_optional_packages(monkeypatch):
    class SyntheticEstimator:
        def __init__(self, **parameters):
            self.parameters = parameters

        def fit(self, features, labels):
            assert len(features) == len(labels) == 2
            return self

        def predict(self, features):
            return [0] * len(features)

        def predict_proba(self, features):
            return [(0.75, 0.25)] * len(features)

    monkeypatch.setattr("fraudguard.benchmark.models.import_module",
                        lambda _: SimpleNamespace(LogisticRegression=SyntheticEstimator))
    model = BenchmarkModel(ModelConfig(fit_mode="SYNTHETIC_TEST"))
    with pytest.raises(PermissionError):
        model.fit(((0.0,), (1.0,)), (0, 1))
    model.fit(((0.0,), (1.0,)), (0, 1), synthetic_fixture=True)
    assert model.predict(((0.0,),)) == [0]
    assert model.predict_proba(((0.0,),)) == [(0.75, 0.25)]


def test_metric_undefined_budget_and_uncertainty():
    report = evaluate_binary((0, 1, 0, 1), (0.1, 0.9, 0.2, 0.8), alert_budget=2)
    assert report["average_precision"] == report["roc_auc"] == 1.0
    assert report["alert_budget_precision"] == 1.0
    assert report["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert evaluate_binary((0, 0), (0.1, 0.2))["average_precision"] is None
    assert evaluate_binary((1, 1), (0.8, 0.9))["roc_auc"] is None
    assert summarize_fold_stability((report, report))["sd_average_precision"] == 0
    cohort_report = evaluate_cohorts((0, 1), (0.1, 0.9), (("NEW",), ("NEW", "RARE")))
    assert cohort_report["NEW"]["average_precision"] == 1.0
    assert cohort_report["RARE"]["roc_auc"] is None
    assert wilson_recall_interval(10, 23) is not None
    assert wilson_recall_interval(0, 0) is None


def test_manifest_fingerprint_checkout_policy_and_readiness_gate():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "configs/datasets/*.v1.json text eol=lf" in attrs
    assert "configs/datasets/manifests/*.json text eol=lf" in attrs
    for path in (ROOT / "configs/datasets/manifests").glob("*.json"):
        manifest = DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
        mapping = next(item for item in (ROOT / "configs/datasets").glob("*.v1.json")
                       if json.loads(item.read_text(encoding="utf-8"))["dataset_id"]
                       == manifest.dataset_id)
        assert b"\r\n" not in mapping.read_bytes()
        assert sha256_file(mapping) == manifest.mapping_config_id
    selected = tuple(item for item in REGISTRY if item.dataset_id == "paysim-v2")
    payload = dict(model_id="synthetic-candidate", model_version="1",
                   dataset_id="paysim-v2", dataset_file_sha256=HASH,
                   feature_set_id=FEATURE_SETS["paysim-v2"],
                   ordered_features=tuple(item.feature_id for item in selected),
                   ordered_types=tuple(item.data_type for item in selected),
                   preprocessing_config_id=HASH,
                   evaluation_protocol="RESTRICTED_RETROSPECTIVE_V1",
                   evaluation_manifest_id=HASH, mapping_config_id=HASH,
                   source_url="https://example.org/synthetic", hyperparameters={},
                   seed=17, train_last_source_bin="5", holdout_first_source_bin="8",
                   runtime_environment="python-3.11-synthetic")
    candidate = CandidateModelManifest(**payload)
    assert candidate.identity == CandidateModelManifest(**payload).identity
    assert candidate.approval_status == "PENDING_REVIEW"
    with pytest.raises(ValidationError):
        CandidateModelManifest(**{**payload, "feature_set_id": "banking-reference"})
    with pytest.raises(ValidationError):
        SearchPlan(max_trials=100)
    assert not SearchPlan().use_final_holdout
    gates = (ROOT / "docs/TRAINING_READINESS_GATES.md").read_text(
        encoding="utf-8"
    )
    assert "Bank-grade point-in-time training" in gates


def test_notebook_templates_are_disabled_and_unexecuted():
    for name in ("paysim", "ulb", "ibm_hi_small"):
        notebook = json.loads((ROOT / "notebooks" / f"{name}_benchmark.ipynb").read_text(
            encoding="utf-8"
        ))
        code = "".join("".join(cell["source"]) for cell in notebook["cells"])
        assert "RUN_TRAINING = False" in code
        assert "def verified_source_rows" in code
        assert "git', 'rev-parse', 'HEAD'" in code
        assert "manifest.license_review != 'APPROVED'" in code
        assert "sha256_file(source)" in code
        assert "header != HEADERS[DATASET_ID]" in code
        assert "iter_adapt_rows(" in code
        assert all(cell.get("execution_count") is None and not cell.get("outputs")
                   for cell in notebook["cells"] if cell["cell_type"] == "code")
        assert "kaggle.json" not in code and "PRIVATE KEY" not in code
