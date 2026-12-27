"""PaySim quality features use source-time history and preserve v1 artifacts."""

import json
from decimal import Decimal, localcontext
from pathlib import Path
from random import Random

import pytest

from fraudguard.benchmark.approval import ExecutionApproval
from fraudguard.benchmark.contracts import HEADERS, adapt_row
from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.paysim_quality import (
    BEHAVIORAL,
    EXPERIMENT_ID,
    FAMILIES,
    INTERACTION,
    TRANSACTIONAL,
)
from fraudguard.benchmark.preprocessing import PreprocessConfig, fit_for_rows_indexed
from fraudguard.benchmark.quality_checkpoint import (
    JOURNAL_NAME,
    initialize_quality_journal,
    load_quality_checkpoint,
    record_quality_pair,
)
from fraudguard.benchmark.quality_consumption import (
    consume_quality_authorization,
    planned_pairs,
    require_quality_unconsumed,
    validate_quality_consumption,
)
from fraudguard.benchmark.real_estimators import NativeFitRequest, native_parameters
from fraudguard.benchmark.scalable import ScalableFeatureConfig, iter_feature_rows
from fraudguard.datasets.manifest import sha256_file

HASH = "a" * 64


def quality_approval() -> ExecutionApproval:
    return ExecutionApproval(
        status="APPROVED", scope="RESEARCH_ONLY", dataset_id="paysim-v2",
        code_revision="c" * 40, dataset_manifest_id="d" * 64,
        source_file_sha256=HASH, expected_source_rows=10,
        split_config_id="e" * 64,
        allowed_models=("xgboost", "lightgbm"),
        model_config_ids={"xgboost": "f" * 64, "lightgbm": "1" * 64},
        max_rss_mb=4096, max_scratch_mb=16384,
        max_training_seconds=900, max_pipeline_seconds=20000,
        max_workers=2, owner_approval_reference="TEST-ONLY",
        legal_clearance_reference="TEST-ONLY",
        acquisition_lineage_reference="TEST-ONLY",
        kaggle_private_execution=False, private_local_execution=True,
        feature_experiment_id=EXPERIMENT_ID,
    )


def record(row: int, step: int, amount: str, origin: str = "A",
           destination: str = "B", category: str = "TRANSFER"):
    values = (str(step), category, amount, origin, "0", "0", destination,
              "0", "0", "0", "0")
    return adapt_row("paysim-v2", HEADERS["paysim-v2"], values, HASH, row)


ROWS = (
    record(2, 1, "10.001"),
    record(3, 1, "20.002"),
    record(4, 2, "5.003"),
    record(5, 2, "7", "C", "D", "PAYMENT"),
    record(6, 26, "3.004"),
    record(7, 27, "1.005"),
)


def emit(rows=ROWS, *, ordered=False):
    config = ScalableFeatureConfig(
        "paysim-v2", HASH, sort_chunk_rows=2, source_is_ordered=ordered,
        feature_set_id="paysim-quality-v2",
    )
    return {item.record.source_row: dict(item.values)
            for item in iter_feature_rows(rows, config)}


def test_source_time_window_pair_and_equal_bin_isolation():
    result = emit()
    assert result[2]["prior_origin_count_24_steps"] == 0
    assert result[3]["prior_origin_amount_24_steps"] == 0
    assert result[2]["origin_amount_pattern_24_steps"] == "NO_OBSERVED_PRIOR"
    assert result[4]["prior_origin_count_24_steps"] == 2
    assert result[4]["prior_origin_amount_24_steps"] == Decimal("30.003")
    assert result[4]["prior_pair_count"] == 2
    assert result[4]["origin_amount_pattern_24_steps"] == "AT_OR_BELOW_PRIOR_MEAN"
    assert result[5]["prior_pair_count"] == 0
    assert result[5]["origin_amount_pattern_24_steps"] == "NO_OBSERVED_PRIOR"
    assert result[6]["prior_origin_count"] == 3
    assert result[6]["prior_origin_count_24_steps"] == 1
    assert result[6]["prior_origin_amount_24_steps"] == Decimal("5.003")
    assert result[6]["origin_amount_pattern_24_steps"] == "AT_OR_BELOW_PRIOR_MEAN"
    assert result[7]["prior_origin_count_24_steps"] == 1
    assert result[7]["prior_origin_amount_24_steps"] == Decimal("3.004")
    assert result[7]["prior_pair_count"] == 4


def test_external_sort_ordered_parity_and_future_invariance():
    shuffled = (ROWS[4], ROWS[2], ROWS[0], ROWS[5], ROWS[3], ROWS[1])
    expected = emit(ROWS, ordered=True)
    assert emit(shuffled) == expected
    assert emit(ROWS[:-1], ordered=True) == {
        row: values for row, values in expected.items() if row != 7
    }


def test_synthetic_reference_parity_across_accounts_and_steps():
    rng = Random(1704)
    rows = tuple(record(
        number, rng.randint(1, 40), str(rng.randint(1, 1000) / 100),
        rng.choice(("A", "B", "C")), rng.choice(("X", "Y")),
    ) for number in range(2, 202))
    emitted = emit(rows)
    for target in rows:
        earlier = tuple(item for item in rows if item.time_bin < target.time_bin)
        window = tuple(item for item in earlier
                       if item.time_bin >= target.time_bin - 24)
        origin, destination = target.grouping_ids
        origin_rows = tuple(item for item in window
                            if item.grouping_ids[0] == origin)
        destination_rows = tuple(item for item in window
                                 if item.grouping_ids[1] == destination)
        source = emitted[target.source_row]
        assert source["prior_origin_count"] == sum(
            item.grouping_ids[0] == origin for item in earlier
        )
        assert source["prior_destination_count"] == sum(
            item.grouping_ids[1] == destination for item in earlier
        )
        assert source["prior_origin_count_24_steps"] == len(origin_rows)
        assert source["prior_destination_count_24_steps"] == len(destination_rows)
        assert source["prior_origin_amount_24_steps"] == sum(
            (dict(item.predictors)["amount"] for item in origin_rows), Decimal(0)
        )
        assert source["prior_destination_amount_24_steps"] == sum(
            (dict(item.predictors)["amount"] for item in destination_rows), Decimal(0)
        )
        assert source["prior_pair_count"] == sum(
            item.grouping_ids == target.grouping_ids for item in earlier
        )
        for role, history in (("origin", origin_rows),
                              ("destination", destination_rows)):
            label = "NO_OBSERVED_PRIOR"
            if history:
                total = sum((dict(item.predictors)["amount"] for item in history),
                            Decimal(0))
                target_amount = dict(target.predictors)["amount"]
                label = ("ABOVE_PRIOR_MEAN" if target_amount * len(history) > total
                         else "AT_OR_BELOW_PRIOR_MEAN")
            assert source[f"{role}_amount_pattern_24_steps"] == label


def test_exact_aggregates_ignore_ambient_decimal_precision():
    expected = emit()
    with localcontext() as context:
        context.prec = 4
        assert emit() == expected
    large = (
        record(2, 1, "123456789012345678901234567890.123456"),
        record(3, 1, "987654321098765432109876543210.654321"),
        record(4, 2, "1"),
    )
    with localcontext() as context:
        context.prec = 3
        assert emit(large)[4]["prior_origin_amount_24_steps"] == Decimal(
            "1111111110111111111011111111100.777777"
        )


def test_family_selection_and_fit_only_schema(tmp_path):
    with IndexedFeatureStore(tmp_path / "features.sqlite3", "paysim-v2", HASH) as store:
        store.ingest(
            ROWS, ScalableFeatureConfig(
                "paysim-v2", HASH, source_is_ordered=True,
                feature_set_id="paysim-quality-v2",
            ), expected_source_rows=len(ROWS),
        )
        assert store.receipt.feature_set_id == "paysim-quality-v2"
        assert FAMILIES[0].selected_features == TRANSACTIONAL
        assert FAMILIES[1].selected_features == BEHAVIORAL
        assert FAMILIES[2].selected_features == (
            TRANSACTIONAL + BEHAVIORAL + INTERACTION
        )
        for family in FAMILIES:
            fitted = fit_for_rows_indexed(
                (2, 3, 4, 5), store,
                PreprocessConfig(selected_features=family.selected_features),
                temp_directory=tmp_path,
            )
            names = fitted.feature_names
            assert len(names) == len(fitted.transform(store.get(6)))
            assert names[0].startswith(family.selected_features[0])
            if family.name == "transactional":
                assert "prior_pair_count" not in names
            else:
                assert "prior_pair_count" in names
            if family.name != "combined":
                assert not any(name.startswith("origin_amount_pattern")
                               for name in names)


def test_v1_and_other_datasets_cannot_acquire_quality_schema():
    baseline = tuple(iter_feature_rows(ROWS, ScalableFeatureConfig(
        "paysim-v2", HASH, source_is_ordered=True,
    )))
    assert len(baseline[0].values) == 4
    with pytest.raises(ValueError, match="Invalid scalable"):
        ScalableFeatureConfig("ulb-creditcard-v3", HASH,
                              feature_set_id="paysim-quality-v2")
    with pytest.raises(ValueError, match="Invalid scalable"):
        ScalableFeatureConfig("paysim-v2", HASH, feature_set_id="unknown")


def test_quality_diagnostic_failure_invalidates_incomplete_store(tmp_path):
    path = tmp_path / "incomplete.sqlite3"
    config = ScalableFeatureConfig(
        "paysim-v2", HASH, source_is_ordered=True,
        feature_set_id="paysim-quality-v2",
    )

    def fail(_item):
        raise RuntimeError("diagnostic failed")

    with IndexedFeatureStore(path, "paysim-v2", HASH) as store:
        with pytest.raises(RuntimeError, match="diagnostic failed"):
            store.ingest(ROWS, config, expected_source_rows=len(ROWS),
                         on_feature=fail)
        with pytest.raises(RuntimeError, match="no completed"):
            _ = store.receipt
    assert not path.exists()


def test_quality_authorization_is_durable_single_use(tmp_path):
    approval = quality_approval()
    digest = "2" * 64
    execution = "3" * 32
    output = tmp_path / "private-run"
    require_quality_unconsumed(tmp_path, digest)
    assert len(planned_pairs()) == 30
    receipt = consume_quality_authorization(
        tmp_path, digest, approval, execution_id=execution, output_dir=output,
    )
    assert validate_quality_consumption(
        tmp_path, digest, approval, execution_id=execution, output_dir=output,
    ) == receipt
    with pytest.raises(PermissionError, match="already consumed"):
        require_quality_unconsumed(tmp_path, digest)
    with pytest.raises(PermissionError, match="consumed by another"):
        consume_quality_authorization(
            tmp_path, digest, approval, execution_id=execution, output_dir=output,
        )
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["authorized_pairs"].pop()
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PermissionError, match="identity changed"):
        validate_quality_consumption(
            tmp_path, digest, approval, execution_id=execution, output_dir=output,
        )


def test_quality_campaign_deadline_is_bounded():
    from fraudguard.benchmark.execution_runtime import WorkerLimits

    assert WorkerLimits(28800, 5120, 16384, 6144, 1024, 30).max_seconds == 28800
    with pytest.raises(ValueError, match="Invalid supervised"):
        WorkerLimits(28801, 5120, 16384, 6144, 1024, 30)


def test_quality_checkpoint_verifies_completed_pair_before_reuse(tmp_path):
    private_root = tmp_path / "data/experiments"
    output = private_root / "interrupted/research"
    pair_dir = output / "fold-1/transactional"
    pair_dir.mkdir(parents=True)
    (output / "INCOMPLETE_RUN").write_text("incomplete", encoding="utf-8")
    approval = quality_approval()
    digest = "2" * 64
    execution = "3" * 32
    receipt_path = consume_quality_authorization(
        tmp_path, digest, approval, execution_id=execution, output_dir=output,
    )
    journal = output / JOURNAL_NAME
    initialize_quality_journal(
        journal, code_revision=approval.code_revision,
        approval_sha256=digest, source_sha256=HASH,
        record_fingerprint="4" * 64, exclusion_fingerprint="5" * 64,
        plan_identity="6" * 64, execution_id=execution,
        recovery_checkpoint_sha256=None,
    )
    artifacts = tuple(pair_dir / name for name in (
        "preprocessing.json", "xgboost.json", "xgboost-result.json",
        "xgboost-outer-validation.jsonl",
    ))
    for index, artifact in enumerate(artifacts):
        artifact.write_text(f"synthetic-{index}", encoding="utf-8")
    report = {"preprocessing_sha256": sha256_file(artifacts[0]),
              "model_sha256": sha256_file(artifacts[1]),
              "native_result_sha256": sha256_file(artifacts[2]),
              "outer_predictions": {"sha256": sha256_file(artifacts[3])}}
    with pytest.raises(ValueError, match="pair order"):
        record_quality_pair(journal, pair=(2, "transactional", "xgboost"),
                            report=report, artifacts=artifacts)
    record_quality_pair(journal, pair=(1, "transactional", "xgboost"),
                        report=report, artifacts=artifacts)
    checkpoint_sha = sha256_file(journal)
    loaded = load_quality_checkpoint(
        journal, expected_sha256=checkpoint_sha, private_root=private_root,
        source_sha256=HASH, code_revision=approval.code_revision,
    )
    assert loaded["completed_order"] == ["1:transactional:xgboost"]
    receipt_bytes = receipt_path.read_bytes()
    altered_receipt = json.loads(receipt_bytes)
    altered_receipt["authorized_pairs"].pop()
    receipt_path.write_text(json.dumps(altered_receipt), encoding="utf-8")
    with pytest.raises(PermissionError, match="receipt changed"):
        load_quality_checkpoint(
            journal, expected_sha256=checkpoint_sha, private_root=private_root,
            source_sha256=HASH, code_revision=approval.code_revision,
        )
    receipt_path.write_bytes(receipt_bytes)
    artifacts[1].write_text("tampered", encoding="utf-8")
    with pytest.raises(PermissionError, match="artifact integrity"):
        load_quality_checkpoint(
            journal, expected_sha256=checkpoint_sha, private_root=private_root,
            source_sha256=HASH, code_revision=approval.code_revision,
        )


def test_quality_checkpoint_accepts_all_30_pairs_after_failed_publication(tmp_path):
    private_root = tmp_path / "data/experiments"
    output = private_root / "failed-publication/research"
    output.mkdir(parents=True)
    (output / "INCOMPLETE_RUN").write_text("incomplete", encoding="utf-8")
    approval = quality_approval()
    digest = "2" * 64
    execution = "3" * 32
    consume_quality_authorization(
        tmp_path, digest, approval, execution_id=execution, output_dir=output,
    )
    journal = output / JOURNAL_NAME
    initialize_quality_journal(
        journal, code_revision=approval.code_revision,
        approval_sha256=digest, source_sha256=HASH,
        record_fingerprint="4" * 64, exclusion_fingerprint="5" * 64,
        plan_identity="6" * 64, execution_id=execution,
        recovery_checkpoint_sha256=None,
    )
    for fold, family, model in planned_pairs():
        directory = output / f"fold-{fold}" / family
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = tuple(directory / name for name in (
            "preprocessing.json", f"{model}{'.json' if model == 'xgboost' else '.txt'}",
            f"{model}-result.json", f"{model}-outer-validation.jsonl",
        ))
        for artifact in artifacts:
            if not artifact.exists():
                artifact.write_text(artifact.name, encoding="utf-8")
        report = {"preprocessing_sha256": sha256_file(artifacts[0]),
                  "model_sha256": sha256_file(artifacts[1]),
                  "native_result_sha256": sha256_file(artifacts[2]),
                  "outer_predictions": {"sha256": sha256_file(artifacts[3])}}
        record_quality_pair(journal, pair=(fold, family, model),
                            report=report, artifacts=artifacts)
    loaded = load_quality_checkpoint(
        journal, expected_sha256=sha256_file(journal),
        private_root=private_root, source_sha256=HASH,
        code_revision=approval.code_revision,
    )
    assert len(loaded["completed_order"]) == 30
    (output / "research-report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="Unverified incomplete"):
        load_quality_checkpoint(
            journal, expected_sha256=sha256_file(journal),
            private_root=private_root, source_sha256=HASH,
            code_revision=approval.code_revision,
        )


@pytest.mark.parametrize("family,expected", [
    ("xgboost", "aucpr"), ("lightgbm", "average_precision"),
])
def test_experimental_early_stop_metric_is_explicit(family, expected):
    paths = (Path(name) for name in (
        "train-x", "train-y", "stop-x", "stop-y", "validation-x",
        "validation-y", "model", "result",
    ))
    request = NativeFitRequest(
        family, "cpu", 17, 2, 100, 20, 9.0, ("amount",), *paths,
        early_stop_metric="average_precision",
    )
    assert native_parameters(request)[
        "eval_metric" if family == "xgboost" else "metric"
    ] == expected
    assert native_parameters(request)["scale_pos_weight"] == 9.0
    with pytest.raises(ValueError, match="Invalid native fit"):
        NativeFitRequest(
            family, "cpu", 17, 2, 100, 20, 9.0, ("amount",),
            *(Path(name) for name in (
                "train-x", "train-y", "stop-x", "stop-y", "validation-x",
                "validation-y", "model", "result",
            )), early_stop_metric="not-a-metric",
        )
