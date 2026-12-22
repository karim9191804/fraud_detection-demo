"""Synthetic-only scalability, chronology and training-plan regressions."""

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from fraudguard.benchmark.cold_start import TrainingHistoryIndex, benchmark_cohorts
from fraudguard.benchmark.contracts import HEADERS, ExcludedRow, adapt_row
from fraudguard.benchmark.features import build_feature_rows, build_feature_rows_reference
from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.pipeline import (
    BoostingRunConfig,
    bounded_search_candidates,
    library_parameters,
    plan_experiment,
    run_synthetic_fold,
)
from fraudguard.benchmark.preprocessing import (
    PreprocessConfig,
    fit_for_fold,
    fit_for_fold_indexed,
)
from fraudguard.benchmark.scalable import ScalableFeatureConfig, iter_feature_rows
from fraudguard.benchmark.temporal import (
    BenchmarkSplitConfig,
    load_split_profile,
    split_benchmark,
)

ROOT = Path(__file__).parents[2]
HASH = "a" * 64


def _validated_receipt(tmp_path, records):
    path = tmp_path / "receipt.sqlite3"
    with IndexedFeatureStore(path, records[0].dataset_id, HASH) as store:
        receipt = store.ingest(records, ScalableFeatureConfig(records[0].dataset_id, HASH),
                               expected_source_rows=len(records))
    assert path.exists()
    return receipt


def _paysim(step: int, row: int, origin: str = "A", destination: str = "B"):
    values = (str(step), "TRANSFER", "10.00", origin, "0", "0", destination,
              "0", "0", str(row % 2), "0")
    return adapt_row("paysim-v2", HEADERS["paysim-v2"], values, HASH, row)


def _ulb(time: str, row: int):
    values = (time, *("-0.1" for _ in range(28)), "10", str(row % 2))
    return adapt_row("ulb-creditcard-v3", HEADERS["ulb-creditcard-v3"], values,
                     HASH, row)


def _ibm(minute: int, row: int, sender: str = "A", receiver: str = "B"):
    values = (f"2022/09/01 00:{minute:02d}", "1", sender, "2", receiver,
              "10", "Swiss Franc", "10", "Swiss Franc", "Wire", str(row % 2))
    return adapt_row("ibm-aml-hi-small-v8", HEADERS["ibm-aml-hi-small-v8"],
                     values, HASH, row)


@pytest.mark.parametrize("dataset_id,records", [
    ("paysim-v2", (_paysim(3, 2), _paysim(1, 3), _paysim(2, 4),
                   _paysim(2, 5), _paysim(4, 6))),
    ("ulb-creditcard-v3", (_ulb("3", 2), _ulb("1", 3), _ulb("2", 4),
                            _ulb("2", 5), _ulb("4", 6))),
    ("ibm-aml-hi-small-v8", (_ibm(3, 2), _ibm(1, 3), _ibm(2, 4),
                              _ibm(2, 5), _ibm(4, 6))),
])
def test_external_sort_and_incremental_feature_parity(dataset_id, records):
    config = ScalableFeatureConfig(dataset_id, HASH, sort_chunk_rows=1,
                                   max_open_runs=2)
    emitted = tuple(iter_feature_rows(iter(records), config))
    assert tuple(item.record.source_row for item in emitted) == (3, 4, 5, 2, 6)
    by_row = {item.record.source_row: item.values for item in emitted}
    assert tuple(by_row[item.source_row] for item in records) == build_feature_rows_reference(
        records
    )
    assert build_feature_rows(records) == build_feature_rows_reference(records)
    if dataset_id == "paysim-v2":
        assert dict(by_row[4])["prior_origin_count"] == Decimal(1)
        assert dict(by_row[5])["prior_origin_count"] == Decimal(1)
    if dataset_id == "ibm-aml-hi-small-v8":
        assert dict(by_row[4])["prior_sender_count"] == Decimal(1)
        assert dict(by_row[5])["prior_sender_count"] == Decimal(1)


def test_future_invariance_order_guard_and_explicit_exclusions():
    earlier = (_paysim(1, 2), _paysim(2, 3))
    future = _paysim(3, 4)
    config = ScalableFeatureConfig("paysim-v2", HASH, sort_chunk_rows=1)
    before = tuple(iter_feature_rows(earlier, config))
    after = tuple(iter_feature_rows((*earlier, future), config))
    assert before == after[:2]
    with pytest.raises(ValueError, match="chronologically ordered"):
        tuple(iter_feature_rows((future, *earlier), ScalableFeatureConfig(
            "paysim-v2", HASH, source_is_ordered=True
        )))
    excluded = ExcludedRow("paysim-v2", HASH, 10, "INVALID_LABEL")
    with pytest.raises(ValueError, match="exclusion sink"):
        tuple(iter_feature_rows((earlier[0], excluded), config))
    reasons: list[ExcludedRow] = []
    assert len(tuple(iter_feature_rows((earlier[0], excluded), config,
                                       on_excluded=reasons.append))) == 1
    assert reasons == [excluded]
    with pytest.raises(ValueError, match="source-file identity"):
        tuple(iter_feature_rows((_paysim(1, 2), _ulb("2", 3)), config))
    other_file = adapt_row("paysim-v2", HEADERS["paysim-v2"],
                           ("1", "TRANSFER", "10", "A", "0", "0", "B",
                            "0", "0", "0", "0"), "b" * 64, 3)
    with pytest.raises(ValueError, match="source-file identity"):
        tuple(iter_feature_rows((earlier[0], other_file), config))
    with pytest.raises(ValueError, match="Duplicate accepted"):
        tuple(iter_feature_rows((earlier[0], earlier[0]), config))


@pytest.mark.parametrize("source_is_ordered", (True, False))
@pytest.mark.parametrize("accepted_first", (True, False))
def test_accepted_excluded_identity_contradiction_in_both_arrival_orders(
    source_is_ordered, accepted_first,
):
    accepted = _paysim(1, 2)
    excluded = ExcludedRow("paysim-v2", HASH, 2, "INVALID_LABEL")
    entries = (accepted, excluded) if accepted_first else (excluded, accepted)
    observed = []
    config = ScalableFeatureConfig("paysim-v2", HASH,
                                   source_is_ordered=source_is_ordered,
                                   sort_chunk_rows=1)
    with pytest.raises(ValueError, match="contradicts excluded"):
        tuple(iter_feature_rows(entries, config, on_excluded=observed.append))
    assert observed == ([] if accepted_first else [excluded])


@pytest.mark.parametrize("source_is_ordered", (True, False))
def test_duplicate_source_identifiers_and_valid_distinct_exclusion(source_is_ordered):
    accepted = _paysim(1, 2)
    excluded = ExcludedRow("paysim-v2", HASH, 3, "INVALID_LABEL")
    config = ScalableFeatureConfig("paysim-v2", HASH,
                                   source_is_ordered=source_is_ordered,
                                   sort_chunk_rows=1)
    with pytest.raises(ValueError, match="Duplicate accepted"):
        tuple(iter_feature_rows((accepted, accepted), config))
    with pytest.raises(ValueError, match="Duplicate excluded"):
        tuple(iter_feature_rows((excluded, excluded), config, on_excluded=lambda _: None))
    observed = []
    valid = tuple(iter_feature_rows((accepted, excluded, _paysim(2, 4)), config,
                                    on_excluded=observed.append))
    assert tuple(item.record.source_row for item in valid) == (2, 4)
    assert observed == [excluded]


def test_failed_and_incomplete_streams_cannot_publish_feature_store(tmp_path):
    config = ScalableFeatureConfig("paysim-v2", HASH, source_is_ordered=True)
    accepted = _paysim(1, 2)
    excluded = ExcludedRow("paysim-v2", HASH, 2, "INVALID_LABEL")
    bad_path = tmp_path / "contradiction.sqlite3"
    with IndexedFeatureStore(bad_path, "paysim-v2", HASH) as store:
        with pytest.raises(ValueError, match="contradicts excluded"):
            store.ingest((accepted, excluded), config, expected_source_rows=1)
        with pytest.raises(RuntimeError, match="no completed"):
            _ = store.receipt
    assert not bad_path.exists()

    short_path = tmp_path / "short.sqlite3"
    with IndexedFeatureStore(short_path, "paysim-v2", HASH) as store:
        with pytest.raises(ValueError, match="Incomplete"):
            store.ingest((accepted,), config, expected_source_rows=2)
    assert not short_path.exists()

    stopped_path = tmp_path / "stopped.sqlite3"
    with IndexedFeatureStore(stopped_path, "paysim-v2", HASH) as store:
        stream = iter_feature_rows((accepted, _paysim(2, 3)), config)
        store.add(next(stream))
        stream.close()
        with pytest.raises(RuntimeError, match="no completed"):
            _ = store.receipt
    assert not stopped_path.exists()

    def interrupted():
        yield accepted
        raise RuntimeError("SOURCE_READ_FAILED")

    interrupted_path = tmp_path / "interrupted.sqlite3"
    with IndexedFeatureStore(interrupted_path, "paysim-v2", HASH) as store:
        with pytest.raises(RuntimeError, match="SOURCE_READ_FAILED"):
            store.ingest(interrupted(), config, expected_source_rows=1)
    assert not interrupted_path.exists()


def test_valid_exclusion_receipt_binds_training_manifest(tmp_path):
    accepted = tuple(_paysim(step, row=2 + (step - 1) * 2 + label)
                     for step in range(1, 9) for label in (0, 1))
    excluded = ExcludedRow("paysim-v2", HASH, 18, "INVALID_LABEL")
    path = tmp_path / "valid.sqlite3"
    observed = []
    with IndexedFeatureStore(path, "paysim-v2", HASH) as store:
        receipt = store.ingest((*accepted, excluded),
                               ScalableFeatureConfig("paysim-v2", HASH),
                               expected_source_rows=17,
                               on_excluded=observed.append)
        assert store.receipt == receipt
    assert path.exists()
    assert observed == [excluded]
    assert receipt.accepted_rows == 16 and receipt.excluded_rows == 1
    manifest = split_benchmark(accepted, (excluded,), BenchmarkSplitConfig("paysim-v2"))
    labels = {item.source_row: item.label for item in accepted}
    model = BoostingRunConfig(dataset_id="paysim-v2", model_family="xgboost")
    assert plan_experiment(manifest, model, labels, receipt=receipt).exclusion_fingerprint == (
        receipt.exclusion_fingerprint
    )
    with pytest.raises(ValueError, match="complete validated source receipt"):
        plan_experiment(manifest, model, labels, receipt=replace(receipt, completed=False))
    with pytest.raises(ValueError, match="complete validated source receipt"):
        plan_experiment(manifest, model, labels,
                        receipt=replace(receipt, record_fingerprint="0" * 64))


def test_fold_cold_start_index_parity_future_and_unsupported_ulb():
    training = (_paysim(1, 2), _paysim(2, 3, origin="C", destination="D"))
    target = _paysim(3, 4)
    index = TrainingHistoryIndex.from_training("paysim-v2", HASH, training)
    assert index.classify(target).cohorts == benchmark_cohorts(target, training)
    assert index.classify(target).history_status == "LIMITED"
    assert index.classify(target).source_history_available
    future_index = TrainingHistoryIndex.from_training("paysim-v2", HASH, (
        *training, _paysim(5, 5, origin="Z", destination="Q")
    ))
    assert future_index.classify(target) == index.classify(target)
    empty = TrainingHistoryIndex.from_training("paysim-v2", HASH, ())
    assert empty.classify(target).history_status == "MISSING"
    assert not empty.classify(target).source_history_available
    same_bin = TrainingHistoryIndex.from_training("paysim-v2", HASH, (
        _paysim(3, 6),
    ))
    assert "ACCOUNT_UNSEEN_IN_TRAINING" in same_bin.classify(target).cohorts
    ulb = _ulb("1", 7)
    unsupported = TrainingHistoryIndex.from_training("ulb-creditcard-v3", HASH, ())
    assert unsupported.classify(ulb).history_status == "UNSUPPORTED"
    assert not unsupported.classify(ulb).source_history_available
    ibm_training = (_ibm(1, 2), _ibm(2, 3, sender="C", receiver="D"))
    ibm_target = _ibm(3, 4)
    ibm_index = TrainingHistoryIndex.from_training("ibm-aml-hi-small-v8", HASH,
                                                   ibm_training)
    assert ibm_index.classify(ibm_target).cohorts == benchmark_cohorts(
        ibm_target, ibm_training
    )


def test_versioned_temporal_profiles_are_disabled_and_dataset_specific():
    profiles = sorted((ROOT / "configs/benchmark/splits").glob("*.v1.json"))
    assert len(profiles) == 3
    loaded = tuple(load_split_profile(path) for path in profiles)
    assert {item.config.dataset_id for item in loaded} == set(HEADERS)
    assert all(item.config.folds == 5 and item.config.require_both_classes
               and not item.execution_approved
               and item.source_window_status == "UNCONFIGURED" for item in loaded)


def test_disabled_boosting_configs_and_bounded_parameter_plan():
    paths = sorted((ROOT / "configs/benchmark/training").glob("*.v1.json"))
    assert len(paths) == 6
    configs = tuple(BoostingRunConfig.model_validate_json(path.read_text(encoding="utf-8"))
                    for path in paths)
    assert {(item.dataset_id, item.model_family) for item in configs} == {
        (dataset, family) for dataset in HEADERS for family in ("xgboost", "lightgbm")
    }
    assert all(item.run_mode == "DISABLED" and item.max_workers <= 8
               and item.primary_metric == "average_precision" for item in configs)
    assert len({item.identity for item in configs}) == 6
    gpu = BoostingRunConfig(dataset_id="paysim-v2", model_family="xgboost",
                            device="gpu")
    assert library_parameters(gpu, class_weight_ratio=3.0)["device"] == "cuda"
    assert library_parameters(configs[0], class_weight_ratio=2.0)[
        "scale_pos_weight"
    ] == 2.0
    assert len(bounded_search_candidates(gpu, ({"max_depth": 4},))) == 1
    with pytest.raises(ValueError, match="trial budget"):
        bounded_search_candidates(gpu, tuple({"max_depth": 4} for _ in range(21)))
    with pytest.raises(ValueError, match="Unsupported boosting"):
        BoostingRunConfig(dataset_id="paysim-v2", model_family="lightgbm",
                          hyperparameters={"max_depth": 4})
    assert json.loads(paths[0].read_text(encoding="utf-8"))["run_mode"] == "DISABLED"


def test_synthetic_fold_plan_training_only_weights_and_artifact_schema(tmp_path):
    records = tuple(_paysim(step, row=2 + (step - 1) * 2 + label,
                            origin=f"A{step}")
                    for step in range(1, 9) for label in (0, 1))
    manifest = split_benchmark(records, (), BenchmarkSplitConfig("paysim-v2"))
    labels = {item.source_row: item.label for item in records}
    features = dict(zip((item.source_row for item in records),
                        build_feature_rows(records), strict=True))
    receipt = _validated_receipt(tmp_path, records)
    assert receipt.record_fingerprint == manifest.record_fingerprint
    disabled = BoostingRunConfig(dataset_id="paysim-v2", model_family="xgboost")
    disabled_plan = plan_experiment(manifest, disabled, labels, receipt=receipt)
    assert len(disabled_plan.folds) == 5
    assert not set(disabled_plan.holdout_rows).intersection(
        row for fold in disabled_plan.folds
        for row in (*fold.train_rows, *fold.validation_rows)
    )
    assert all(fold.class_weight_ratio == 1.0 for fold in disabled_plan.folds)
    synthetic = BoostingRunConfig(dataset_id="paysim-v2", model_family="xgboost",
                                  run_mode="SYNTHETIC_TEST")
    plan = plan_experiment(manifest, synthetic, labels, receipt=receipt)
    fold = manifest.folds[0]

    class FakeEstimator:
        def fit(self, train_features, train_labels, validation_features,
                validation_labels, *, parameters):
            assert len(train_features) == len(train_labels) == len(fold.train_rows)
            assert len(validation_features) == len(validation_labels) == len(
                fold.validation_rows
            )
            assert parameters["early_stopping_rounds"] == 30
            assert parameters["class_weight_ratio"] == 1.0
            self.validation_count = len(validation_features)

        def predict_proba(self, values):
            assert len(values) == self.validation_count
            return tuple((0.8, 0.2) if index == 0 else (0.2, 0.8)
                         for index in range(len(values)))

    estimator = FakeEstimator()
    with pytest.raises(PermissionError, match="disabled"):
        run_synthetic_fold(plan, fold, synthetic, PreprocessConfig(), features,
                           labels, estimator)
    report = run_synthetic_fold(plan, fold, synthetic, PreprocessConfig(), features,
                                labels, estimator, synthetic_fixture=True)
    assert report.metrics["observations"] == 2
    assert report.metrics["average_precision"] == 1.0
    assert report.artifact_metadata["transformed_feature_names"] == (
        "amount", "transaction_type=TRANSFER", "prior_origin_count",
        "prior_destination_count",
    )
    assert not report.artifact_metadata["ready_for_production"]
    altered_holdout = dict(features)
    for row in manifest.holdout_rows:
        altered_holdout[row] = (("amount", Decimal("999999")),)
    repeated = run_synthetic_fold(plan, fold, synthetic, PreprocessConfig(),
                                   altered_holdout, labels, FakeEstimator(),
                                   synthetic_fixture=True)
    assert repeated == report


def test_disk_indexed_preprocessing_parity_batches_and_holdout_isolation(tmp_path):
    records = tuple(_paysim(step, row=2 + (step - 1) * 2 + label,
                            origin=f"A{step}")
                    for step in range(1, 9) for label in (0, 1))
    manifest = split_benchmark(records, (), BenchmarkSplitConfig("paysim-v2"))
    fold = manifest.folds[0]
    policy = PreprocessConfig(numeric_scaling="standard")
    values_by_row = dict(zip((item.source_row for item in records),
                             build_feature_rows(records), strict=True))
    expected = fit_for_fold(fold, values_by_row, policy)
    with IndexedFeatureStore(tmp_path / "features.sqlite3", "paysim-v2", HASH) as store:
        receipt = store.ingest(records, ScalableFeatureConfig("paysim-v2", HASH),
                               expected_source_rows=len(records))
        assert receipt.record_fingerprint == manifest.record_fingerprint
        indexed = fit_for_fold_indexed(fold, store, policy, temp_directory=tmp_path)
        assert indexed.feature_names == expected.feature_names
        assert indexed.artifact_metadata() == expected.artifact_metadata()
        assert indexed.numeric == expected.numeric
        batches = tuple(store.iter_batches(fold.validation_rows, batch_size=1))
        assert len(batches) == len(fold.validation_rows)
        assert all(indexed.transform(values) == expected.transform(values)
                   for batch in batches for _, values in batch)
        with pytest.raises(RuntimeError, match="not accepting"):
            store.add(next(iter_feature_rows(records[:1], ScalableFeatureConfig(
                "paysim-v2", HASH
            ))))
        with pytest.raises(ValueError, match="batch size"):
            tuple(store.iter_batches(fold.validation_rows, batch_size=0))
    with pytest.raises(ValueError, match="new path"):
        IndexedFeatureStore(tmp_path / "features.sqlite3", "paysim-v2", HASH)


def test_training_only_resampling_recomputes_fit_weight_from_selected_rows(tmp_path):
    records = [_paysim(step, row=2 + (step - 1) * 2 + label,
                       origin=f"A{step}")
               for step in range(1, 9) for label in (0, 1)]
    records[1] = replace(records[1], label=0)
    manifest = split_benchmark(tuple(records), (), BenchmarkSplitConfig("paysim-v2"))
    labels = {item.source_row: item.label for item in records}
    features = dict(zip((item.source_row for item in records),
                        build_feature_rows(tuple(records)), strict=True))
    config = BoostingRunConfig(dataset_id="paysim-v2", model_family="xgboost",
                               run_mode="SYNTHETIC_TEST")
    receipt = _validated_receipt(tmp_path, tuple(records))
    plan = plan_experiment(manifest, config, labels, receipt=receipt)
    assert plan.folds[0].class_weight_ratio == 3.0

    class RatioEstimator:
        def fit(self, train_features, train_labels, validation_features,
                validation_labels, *, parameters):
            assert len(train_features) == len(train_labels) == 2
            assert parameters["class_weight_ratio"] == 1.0
            assert parameters["library_parameters"]["scale_pos_weight"] == 1.0

        def predict_proba(self, values):
            return tuple((0.8, 0.2) for _ in values)

    policy = PreprocessConfig(training_only_resampling="deterministic_undersample",
                              max_negative_to_positive=1)
    report = run_synthetic_fold(plan, manifest.folds[0], config, policy,
                                features, labels, RatioEstimator(),
                                synthetic_fixture=True)
    assert report.metrics["observations"] == len(manifest.folds[0].validation_rows)


def test_kaggle_templates_remain_disabled_and_use_shared_scalable_modules():
    for name in ("paysim", "ulb", "ibm_hi_small"):
        notebook = json.loads((ROOT / "notebooks" / f"{name}_benchmark.ipynb").read_text(
            encoding="utf-8"
        ))
        code = "".join("".join(cell["source"]) for cell in notebook["cells"])
        assert "RUN_TRAINING = False" in code
        assert "ScalableFeatureConfig, iter_feature_rows" in code
        assert "load_split_profile" in code and "BoostingRunConfig" in code
        assert "kaggle.json" not in code and "PRIVATE KEY" not in code
        assert all(cell.get("execution_count") is None and not cell.get("outputs")
                   for cell in notebook["cells"] if cell["cell_type"] == "code")
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{name}.ipynb", "exec")
