"""Increment 7B.2 governance and bounded process regressions (no public fitting)."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from fraudguard.benchmark.approval import ExecutionApproval, load_execution_approval
from fraudguard.benchmark.approved_pipeline import (
    execute_approved_research,
    training_class_weight_ratio,
    write_outer_predictions,
)
from fraudguard.benchmark.cold_start import TrainingHistoryIndex
from fraudguard.benchmark.contracts import HEADERS, adapt_row
from fraudguard.benchmark.disk_temporal import (
    SourceWindowConfig,
    load_candidate_window_profile,
    plan_disk_temporal,
)
from fraudguard.benchmark.execution_runtime import (
    WorkerLimits,
    _scratch_bytes,
    run_bounded_worker,
)
from fraudguard.benchmark.indexed_store import ClassSupport, IndexedFeatureStore
from fraudguard.benchmark.native_runner import run_native_fit
from fraudguard.benchmark.pipeline import BoostingRunConfig, library_parameters
from fraudguard.benchmark.real_estimators import NativeFitRequest, native_parameters
from fraudguard.benchmark.research_supervision import ResearchRunSupervisor
from fraudguard.benchmark.scalable import ScalableFeatureConfig
from fraudguard.datasets.manifest import DatasetManifest, sha256_file
from scripts.build_increment6_artifacts import (
    DATASETS,
    license_review_status,
    read_profile,
)
from scripts.export_increment7b2_validation import align_outer_predictions

ROOT = Path(__file__).parents[2]
DATASET = "ulb-creditcard-v3"
FILE_SHA = "a" * 64
CODE_SHA = "b" * 40
SPLIT_SHA = "c" * 64


def test_experiment_requirements_have_one_authoritative_specification():
    legacy = (ROOT / "requirements-benchmark.optional.txt").read_text(encoding="utf-8")
    active = (ROOT / "requirements-ml-experiment.txt").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/v2-foundation-ci.yml").read_text(
        encoding="utf-8"
    )
    legacy_lines = [line.strip() for line in legacy.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    assert legacy_lines == ["-r requirements-ml-experiment.txt"]
    assert "requirements-ml-experiment.txt" in workflow
    assert "xgboost==3.1.3" in active
    assert "lightgbm==4.7.0" in active


def _manifest():
    path = ROOT / "configs/datasets/manifests/ulb-creditcard-v3.json"
    return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))


def test_scoped_ulb_rights_review_does_not_open_public_execution(tmp_path):
    manifest = _manifest()
    assert manifest.license_review == "APPROVED"
    assert manifest.kaggle_ref == "mlg-ulb/creditcardfraud"
    assert manifest.kaggle_version == 3
    assert manifest.file_sha256["creditcard.csv"] == (
        "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
    )
    windows = load_candidate_window_profile(
        ROOT / "configs/benchmark/windows/ulb.v1.json"
    )
    assert not windows.execution_approved
    for family in ("xgboost", "lightgbm"):
        config = BoostingRunConfig.model_validate_json((
            ROOT / "configs/benchmark/training" / f"ulb_{family}.v1.json"
        ).read_text(encoding="utf-8"))
        assert config.run_mode == "DISABLED"
    for dataset in ("ibm-aml-hi-small-v8",):
        other = DatasetManifest.model_validate_json((
            ROOT / "configs/datasets/manifests" / f"{dataset}.json"
        ).read_text(encoding="utf-8"))
        assert other.license_review == "PENDING"
    with pytest.raises(FileNotFoundError):
        load_execution_approval(
            tmp_path / "missing-external-approval.json",
            expected_record_sha256="0" * 64,
            manifest=manifest, code_revision=CODE_SHA,
            split_config_id=windows.identity,
            source_file_sha256=manifest.file_sha256["creditcard.csv"],
            expected_source_rows=284807,
        )


def test_manifest_generation_requires_the_exact_verified_ulb_v3_profile():
    data = DATASETS[DATASET]
    profile = read_profile(DATASET)
    assert profile is not None
    assert license_review_status(DATASET, data, profile) == "APPROVED"
    assert license_review_status(DATASET, data, None) == "PENDING"
    for field, value in (
        ("dataset_id", "another-dataset"),
        ("file_name", "different.csv"),
        ("file_sha256", "0" * 64),
        ("file_bytes", profile["file_bytes"] + 1),
        ("rows", profile["rows"] + 1),
    ):
        assert license_review_status(DATASET, data, {**profile, field: value}) == "PENDING"
    assert license_review_status(DATASET, {**data, "version": 4}, profile) == "PENDING"
    assert license_review_status(DATASET, {**data, "kaggle_ref": "another/source"},
                                 profile) == "PENDING"
    for dataset in ("ibm-aml-hi-small-v8",):
        assert license_review_status(dataset, DATASETS[dataset],
                                     read_profile(dataset)) == "PENDING"


def test_scoped_paysim_research_review_preserves_execution_gate(tmp_path):
    dataset = "paysim-v2"
    manifest = DatasetManifest.model_validate_json((
        ROOT / "configs/datasets/manifests/paysim-v2.json"
    ).read_text(encoding="utf-8"))
    profile = read_profile(dataset)
    assert profile is not None
    assert manifest.license_review == "APPROVED"
    assert manifest.kaggle_ref == "ealaxi/paysim1"
    assert manifest.kaggle_version == 2
    assert manifest.file_sha256[profile["file_name"]] == profile["file_sha256"]
    assert license_review_status(dataset, DATASETS[dataset], profile) == "APPROVED"
    for field, value in (("file_sha256", "0" * 64),
                         ("rows", profile["rows"] - 1),
                         ("file_bytes", profile["file_bytes"] - 1)):
        assert license_review_status(dataset, DATASETS[dataset],
                                     {**profile, field: value}) == "PENDING"
    assert license_review_status(dataset, {**DATASETS[dataset], "version": 3},
                                 profile) == "PENDING"
    windows = load_candidate_window_profile(
        ROOT / "configs/benchmark/windows/paysim.v1.json"
    )
    assert not windows.execution_approved
    assert len(windows.validation_windows) == 5
    for family in ("xgboost", "lightgbm"):
        config = BoostingRunConfig.model_validate_json((
            ROOT / "configs/benchmark/training" / f"paysim_{family}.v1.json"
        ).read_text(encoding="utf-8"))
        assert config.run_mode == "DISABLED"
    with pytest.raises(FileNotFoundError):
        load_execution_approval(
            tmp_path / "missing-paysim-approval.json",
            expected_record_sha256="0" * 64,
            manifest=manifest, code_revision=CODE_SHA,
            split_config_id=windows.identity,
            source_file_sha256=profile["file_sha256"],
            expected_source_rows=profile["rows"],
        )


def test_saved_outer_predictions_keep_source_identity_and_holdout_seal():
    seen = set()
    result = tuple(align_outer_predictions(
        ((2, 12, 1), (3, 12, 0)), (0.9, 0.1), (0.8, 0.2),
        fold=1, holdout_start=42, seen=seen,
    ))
    assert [item["source_row"] for item in result] == [2, 3]
    assert [item["label"] for item in result] == [1, 0]
    with pytest.raises(ValueError, match="identity"):
        tuple(align_outer_predictions(((2, 18, 1),), (0.9,), (0.8,),
                                      fold=2, holdout_start=42, seen=seen))
    with pytest.raises(ValueError, match="identity"):
        tuple(align_outer_predictions(((4, 42, 1),), (0.9,), (0.8,),
                                      fold=2, holdout_start=42, seen=set()))
    with pytest.raises(ValueError, match="count"):
        tuple(align_outer_predictions(((4, 18, 1),), (0.9,), (),
                                      fold=2, holdout_start=42, seen=set()))


def test_private_outer_prediction_export_is_atomic_and_source_linked(tmp_path):
    path = tmp_path / "xgboost-outer-validation.jsonl"
    metadata = ((2, 4, 1, ("C1", "D1")), (3, 4, 0, ("C2", "D2")))
    row_hash = hashlib.sha256(b"2\n3\n").hexdigest()
    manifest = write_outer_predictions(
        path, fold_number=1, metadata=metadata, probabilities=(0.9, 0.1),
        expected_source_row_sha256=row_hash,
    )
    assert manifest == {"file": path.name, "rows": 2,
                        "sha256": sha256_file(path),
                        "source_row_sha256": row_hash}
    assert [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines()] == [
            {"source_row": 2, "fold": 1, "label": 1, "probability": 0.9},
            {"source_row": 3, "fold": 1, "label": 0, "probability": 0.1},
        ]
    with pytest.raises(ValueError, match="export request"):
        write_outer_predictions(path, fold_number=1, metadata=metadata,
                                probabilities=(0.9, 0.1),
                                expected_source_row_sha256=row_hash)
    bad = tmp_path / "invalid.jsonl"
    with pytest.raises(ValueError, match="row"):
        write_outer_predictions(bad, fold_number=2, metadata=metadata,
                                probabilities=(0.9, float("nan")),
                                expected_source_row_sha256=row_hash)
    assert not bad.exists()
    assert not bad.with_name(bad.name + ".partial").exists()
    mismatch = tmp_path / "misaligned.jsonl"
    with pytest.raises(ValueError, match="row order mismatch"):
        write_outer_predictions(mismatch, fold_number=1,
                                metadata=tuple(reversed(metadata)),
                                probabilities=(0.1, 0.9),
                                expected_source_row_sha256=row_hash)
    assert not mismatch.exists()
    assert not mismatch.with_name(mismatch.name + ".partial").exists()


def test_scratch_monitor_tolerates_disappearing_worker_temporary_paths(
    tmp_path, monkeypatch,
):
    (tmp_path / "kept").write_bytes(b"abc")

    def disappearing_walk(_path, *, onerror):
        onerror(FileNotFoundError("completed temporary directory"))
        yield str(tmp_path), [], ["kept", "already-removed"]

    monkeypatch.setattr(os, "walk", disappearing_walk)
    assert _scratch_bytes(tmp_path) == 3


def test_research_supervisor_rejects_duplicate_runs_and_persists_trace(tmp_path):
    def snapshot(_directory):
        return {"available_physical_ram_bytes": 1000,
                "parent_rss_bytes": 200, "worker_rss_bytes": 100,
                "aggregate_rss_bytes": 300, "scratch_bytes": 50}

    first_dir = tmp_path / "first"
    first = ResearchRunSupervisor(tmp_path / "locks", first_dir, DATASET,
                                  FILE_SHA, interval_seconds=0.01,
                                  snapshot=snapshot)
    first.acquire()
    first_dir.mkdir()
    first.start()
    time.sleep(0.03)
    second = ResearchRunSupervisor(tmp_path / "locks", tmp_path / "second",
                                   DATASET, FILE_SHA, snapshot=snapshot)
    with pytest.raises(RuntimeError, match="already active"):
        second.acquire()
    assert not second.output_dir.exists()
    first.finish()
    events = [json.loads(line) for line in (
        first_dir / "resource-trace.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "STARTED"
    assert any(item["event"] == "SAMPLE" and
               item["aggregate_rss_bytes"] == 300 for item in events)
    assert events[-1]["event"] == "COMPLETED"
    assert events[-1]["exit_status"] == 0
    assert all(item["execution_id"] == first.execution_id for item in events)
    assert not first.lock_path.exists()

    failed_dir = tmp_path / "failed"
    failed = ResearchRunSupervisor(tmp_path / "locks", failed_dir, DATASET,
                                   FILE_SHA, snapshot=snapshot)
    failed.acquire()
    failed_dir.mkdir()
    failed.start()
    failed.finish(RuntimeError("synthetic failure"))
    tail = json.loads((failed_dir / "resource-trace.jsonl").read_text(
        encoding="utf-8").splitlines()[-1])
    assert tail["event"] == "FAILED"
    assert tail["exit_status"] == 1
    assert tail["failure_type"] == "RuntimeError"
    assert not failed.lock_path.exists()

    broken_dir = tmp_path / "broken-monitor"
    def broken_snapshot(_directory):
        raise OSError("synthetic monitoring failure")

    broken = ResearchRunSupervisor(tmp_path / "locks", broken_dir, DATASET,
                                   FILE_SHA, interval_seconds=0.01,
                                   snapshot=broken_snapshot)
    broken.acquire()
    broken_dir.mkdir()
    broken.start()
    time.sleep(0.03)
    with pytest.raises(RuntimeError, match="resource trace failed"):
        broken.finish()
    broken_tail = json.loads((broken_dir / "resource-trace.jsonl").read_text(
        encoding="utf-8").splitlines()[-1])
    assert broken_tail["event"] == "FAILED"
    assert broken_tail["exit_status"] == 1
    assert not broken.lock_path.exists()


def _approval(manifest: DatasetManifest) -> ExecutionApproval:
    return ExecutionApproval(
        status="APPROVED", scope="RESEARCH_ONLY", dataset_id=DATASET,
        code_revision=CODE_SHA, dataset_manifest_id=manifest.identity,
        source_file_sha256=FILE_SHA, expected_source_rows=12,
        split_config_id=SPLIT_SHA, allowed_models=("xgboost", "lightgbm"),
        model_config_ids={"xgboost": "d" * 64, "lightgbm": "e" * 64},
        max_rss_mb=512, max_scratch_mb=512, max_training_seconds=10,
        max_workers=2, owner_approval_reference="OWNER-TEST",
        legal_clearance_reference="LEGAL-TEST",
        acquisition_lineage_reference="SOURCE-TEST", kaggle_private_execution=True,
    )


def test_execution_approval_requires_independent_digest_and_matching_scope(tmp_path):
    manifest = _manifest()
    record = _approval(manifest)
    path = tmp_path / "external-approval.json"
    path.write_text(record.model_dump_json(), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    kwargs = dict(expected_record_sha256=digest, manifest=manifest, code_revision=CODE_SHA,
                  split_config_id=SPLIT_SHA, source_file_sha256=FILE_SHA,
                  expected_source_rows=12)
    assert load_execution_approval(path, **kwargs) == record
    from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID

    with pytest.raises(PermissionError, match="Feature experiment"):
        load_execution_approval(path, **kwargs, feature_experiment_id=EXPERIMENT_ID)
    quality_record = record.model_copy(update={"feature_experiment_id": EXPERIMENT_ID})
    quality_path = tmp_path / "quality-approval.json"
    quality_path.write_text(quality_record.model_dump_json(), encoding="utf-8")
    quality_kwargs = {**kwargs, "expected_record_sha256": hashlib.sha256(
        quality_path.read_bytes()).hexdigest()}
    with pytest.raises(PermissionError, match="Feature experiment"):
        load_execution_approval(quality_path, **quality_kwargs)
    assert load_execution_approval(
        quality_path, **quality_kwargs, feature_experiment_id=EXPERIMENT_ID,
    ) == quality_record
    reuse_record = quality_record.model_copy(update={
        "feature_store_reuse_sha256": "f" * 64,
    })
    reuse_path = tmp_path / "reuse-approval.json"
    reuse_path.write_text(reuse_record.model_dump_json(), encoding="utf-8")
    reuse_kwargs = {**quality_kwargs, "expected_record_sha256": hashlib.sha256(
        reuse_path.read_bytes()).hexdigest(), "feature_experiment_id": EXPERIMENT_ID}
    with pytest.raises(PermissionError, match="reuse"):
        load_execution_approval(reuse_path, **reuse_kwargs)
    assert load_execution_approval(
        reuse_path, **reuse_kwargs, feature_store_reuse_sha256="f" * 64,
    ) == reuse_record
    with pytest.raises(ValueError, match="reuse"):
        ExecutionApproval.model_validate({**record.model_dump(),
                                          "feature_store_reuse_sha256": "f" * 64})
    with pytest.raises(PermissionError, match="digest"):
        load_execution_approval(path, **{**kwargs, "expected_record_sha256": "0" * 64})
    with pytest.raises(PermissionError, match="not approved"):
        load_execution_approval(path, **{**kwargs, "code_revision": "0" * 40})
    with pytest.raises(PermissionError, match="not approved"):
        load_execution_approval(path, **{**kwargs, "expected_source_rows": 11})
    pending = manifest.model_copy(update={"license_review": "PENDING"})
    with pytest.raises(PermissionError, match="not approved"):
        load_execution_approval(path, **{**kwargs, "manifest": pending})
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="digest"):
        load_execution_approval(path, **kwargs)


def test_execution_approval_rejects_wrong_models_and_unbounded_values():
    record = _approval(_manifest())
    with pytest.raises(ValueError, match="Incomplete"):
        ExecutionApproval.model_validate({**record.model_dump(), "allowed_models": ()})
    with pytest.raises(ValueError):
        ExecutionApproval.model_validate({**record.model_dump(), "max_workers": 100})


def test_quality_recovery_requires_new_checkpoint_bound_approval(tmp_path):
    from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID

    manifest = _manifest()
    base = _approval(manifest)
    with pytest.raises(ValueError, match="quality recovery"):
        ExecutionApproval.model_validate({
            **base.model_dump(), "feature_experiment_id": EXPERIMENT_ID,
            "quality_recovery_checkpoint_sha256": "a" * 64,
        })
    recovery = ExecutionApproval.model_validate({
        **base.model_dump(), "feature_experiment_id": EXPERIMENT_ID,
        "quality_recovery_checkpoint_sha256": "a" * 64,
        "quality_original_approval_sha256": "b" * 64,
    })
    path = tmp_path / "recovery-approval.json"
    path.write_text(recovery.model_dump_json(), encoding="utf-8")
    kwargs = dict(expected_record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  manifest=manifest, code_revision=CODE_SHA,
                  split_config_id=SPLIT_SHA, source_file_sha256=FILE_SHA,
                  expected_source_rows=12, feature_experiment_id=EXPERIMENT_ID)
    with pytest.raises(PermissionError, match="checkpoint"):
        load_execution_approval(path, **kwargs)
    assert load_execution_approval(
        path, **kwargs, quality_recovery_checkpoint_sha256="a" * 64,
    ) == recovery


def test_baseline_execution_approval_cannot_select_new_stop_metric(tmp_path):
    paths = tuple(tmp_path / name for name in (
        "train-x", "train-y", "early-x", "early-y",
        "validation-x", "validation-y",
    ))
    request = NativeFitRequest(
        "lightgbm", "cpu", 17, 1, 20, 3, 1.0, ("amount",), *paths,
        tmp_path / "model.txt", tmp_path / "result.json",
        early_stop_metric="average_precision",
    )
    with pytest.raises(PermissionError, match="owner approval"):
        run_native_fit(request, scratch=tmp_path,
                       limits=WorkerLimits(10, 512, 512),
                       approval=_approval(_manifest()))
    assert not request.model_path.exists()


def test_execution_approval_requires_exactly_one_private_execution_location(tmp_path):
    manifest = _manifest()
    record = _approval(manifest)
    local = ExecutionApproval.model_validate({**record.model_dump(),
                                              "kaggle_private_execution": False,
                                              "private_local_execution": True})
    assert local.private_local_execution and not local.kaggle_private_execution
    path = tmp_path / "private-local-approval.json"
    path.write_text(local.model_dump_json(), encoding="utf-8")
    assert load_execution_approval(
        path, expected_record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        manifest=manifest, code_revision=CODE_SHA, split_config_id=SPLIT_SHA,
        source_file_sha256=FILE_SHA, expected_source_rows=12,
    ) == local
    for kaggle, private_local in ((False, False), (True, True)):
        with pytest.raises(ValueError, match="Incomplete"):
            ExecutionApproval.model_validate({**record.model_dump(),
                                              "kaggle_private_execution": kaggle,
                                              "private_local_execution": private_local})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_search_parameters_and_weights_fail_closed(value):
    with pytest.raises(ValueError):
        BoostingRunConfig(dataset_id=DATASET, model_family="xgboost",
                          hyperparameters={"learning_rate": value})
    with pytest.raises(ValueError):
        library_parameters(BoostingRunConfig(dataset_id=DATASET,
                                             model_family="xgboost"),
                           class_weight_ratio=value)


def test_class_weight_uses_fit_only_negative_to_positive_support():
    assert training_class_weight_ratio(ClassSupport(10, 90), "training_ratio") == 9.0
    assert training_class_weight_ratio(ClassSupport(10, 90), "none") == 1.0
    with pytest.raises(ValueError, match="fit-only"):
        training_class_weight_ratio(ClassSupport(0, 90), "training_ratio")
    with pytest.raises(ValueError, match="fit-only"):
        training_class_weight_ratio((90, 10), "training_ratio")


def _class_support_source(fit_positive: int, late_positive: int):
    row = 2
    for hour in range(9):
        count = 100 if hour < 2 else 10
        positive = fit_positive // 2 if hour < 2 else late_positive
        for index in range(count):
            label = int(index < positive)
            values = (str(hour * 3600 + index),
                      *("0.1" for _ in range(28)), "10", str(label))
            yield adapt_row(DATASET, HEADERS[DATASET], values, FILE_SHA, row)
            row += 1


@pytest.mark.parametrize("fit_positive,policy,expected", [
    (20, "training_ratio", 9.0),
    (100, "training_ratio", 1.0),
    (180, "training_ratio", 20 / 180),
    (20, "none", 1.0),
])
@pytest.mark.parametrize("late_positive", [1, 9])
def test_indexed_fold_support_flows_to_both_native_estimators(
    tmp_path, fit_positive, policy, expected, late_positive,
):
    with IndexedFeatureStore(tmp_path / "features.sqlite3", DATASET, FILE_SHA) as store:
        store.ingest(_class_support_source(fit_positive, late_positive),
                     ScalableFeatureConfig(DATASET, FILE_SHA),
                     expected_source_rows=270)
        plan = plan_disk_temporal(
            store,
            SourceWindowConfig(DATASET, FILE_SHA, 270,
                               tuple((hour, hour) for hour in range(3, 8)),
                               (8, 8)),
        )
        assert plan.holdout_sealed and len(plan.folds) == 5
        fold = plan.folds[0]
        assert fold.fit_support == ClassSupport(fit_positive, 200 - fit_positive)
        assert fold.inner_stop_support == ClassSupport(late_positive,
                                                       10 - late_positive)
        assert fold.validation_support == ClassSupport(late_positive,
                                                       10 - late_positive)
        assert plan.holdout_support == ClassSupport(late_positive,
                                                   10 - late_positive)
        labels = tuple(store.label_for_row(row) for row in store.iter_bucket_rows(
            *fold.fit_window))
        label_support = ClassSupport(sum(labels), len(labels) - sum(labels))
        assert label_support == fold.fit_support
        ratio = training_class_weight_ratio(fold.fit_support, policy)
        assert ratio == expected
        for family in ("xgboost", "lightgbm"):
            paths = [tmp_path / f"{family}_{name}.npy" for name in
                     ("train_x", "train_y", "early_x", "early_y",
                      "validation_x", "validation_y")]
            request = NativeFitRequest(
                family, "cpu", 17, 2, 40, 5, ratio, ("amount",),
                *paths, tmp_path / f"{family}.model",
                tmp_path / f"{family}.json",
            )
            assert native_parameters(request)["scale_pos_weight"] == expected


@pytest.mark.parametrize("fit_positive", [0, 200])
def test_disk_planner_rejects_fit_missing_a_class(tmp_path, fit_positive):
    with IndexedFeatureStore(tmp_path / "features.sqlite3", DATASET, FILE_SHA) as store:
        store.ingest(_class_support_source(fit_positive, 1),
                     ScalableFeatureConfig(DATASET, FILE_SHA),
                     expected_source_rows=270)
        windows = SourceWindowConfig(DATASET, FILE_SHA, 270,
                                     tuple((hour, hour) for hour in range(3, 8)),
                                     (8, 8))
        with pytest.raises(ValueError, match="lacks both source classes"):
            plan_disk_temporal(store, windows)


def test_worker_deadline_and_resource_failure_kill_process(tmp_path):
    limits = WorkerLimits(max_seconds=1, max_rss_mb=512, max_scratch_mb=1)
    with pytest.raises(TimeoutError, match="deadline"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path, limits=limits)
    with pytest.raises(MemoryError, match="RSS budget"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path,
                           limits=WorkerLimits(10, 1, 1))
    (tmp_path / "large").write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(RuntimeError, match="scratch budget"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path,
                           limits=WorkerLimits(10, 512, 1))


def test_short_worker_final_scratch_breach_is_rejected(tmp_path):
    writer = ("import pathlib,sys; "
              "pathlib.Path(sys.argv[1]).write_bytes(b'x' * (2 * 1024 * 1024))")
    with pytest.raises(RuntimeError, match="scratch budget"):
        run_bounded_worker((sys.executable, "-c", writer,
                            str(tmp_path / "short-worker-output")),
                           scratch=tmp_path, limits=WorkerLimits(10, 512, 1))


def test_reused_external_store_counts_toward_aggregate_scratch(tmp_path):
    command = (sys.executable, "-c", "import time; time.sleep(2)")
    with pytest.raises(ValueError, match="Worker command"):
        run_bounded_worker(command, scratch=tmp_path,
                           limits=WorkerLimits(10, 512, 1),
                           external_scratch_bytes=-1)
    with pytest.raises(RuntimeError, match="scratch budget"):
        run_bounded_worker(command, scratch=tmp_path,
                           limits=WorkerLimits(10, 512, 1),
                           external_scratch_bytes=1024 * 1024 + 1)


def test_final_scratch_check_records_peak_and_kills_known_descendant(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import execution_runtime

    class ShortProcess:
        pid = 12345
        returncode = 0
        polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

        def wait(self):
            return 0

    class Child:
        pid = 23456
        killed = False

        def memory_info(self):
            return SimpleNamespace(rss=100)

        def kill(self):
            self.killed = True

    class Root:
        def children(self, recursive):
            assert recursive
            return [child]

        def memory_info(self):
            return SimpleNamespace(rss=100)

    child = Child()
    process = ShortProcess()
    fake_psutil = SimpleNamespace(Process=lambda _pid: Root(),
                                  NoSuchProcess=type("NoSuchProcess", (Exception,), {}),
                                  wait_procs=lambda _children, timeout: None)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setattr(execution_runtime.subprocess, "Popen",
                        lambda *_args, **_kwargs: process)
    scans = 0

    def final_burst(_path):
        nonlocal scans
        scans += 1
        return 0 if scans == 1 else 2 * 1024 * 1024

    monkeypatch.setattr(execution_runtime, "_scratch_bytes", final_burst)
    trace_path = tmp_path / "trace.jsonl"
    with pytest.raises(RuntimeError, match="scratch budget"):
        run_bounded_worker((sys.executable, "synthetic-short-worker"),
                           scratch=tmp_path, limits=WorkerLimits(10, 512, 1),
                           trace_path=trace_path, require_process_tree=True)
    trace = [json.loads(line) for line in trace_path.read_text(
        encoding="utf-8").splitlines()]
    assert trace[-1]["event"] == "FINAL"
    assert trace[-1]["scratch_bytes"] == 2 * 1024 * 1024
    assert child.killed


def test_final_elapsed_deadline_is_enforced_after_short_worker_exit(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import execution_runtime

    class ShortProcess:
        pid = 12345
        returncode = 0
        polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

        def wait(self):
            return 0

    clock = iter((0.0, 0.1, 1.1, 1.2))
    monkeypatch.setattr(execution_runtime, "time", SimpleNamespace(
        monotonic=lambda: next(clock), sleep=lambda _seconds: None,
    ))
    monkeypatch.setattr(execution_runtime.subprocess, "Popen",
                        lambda *_args, **_kwargs: ShortProcess())
    monkeypatch.setattr(execution_runtime, "_rss_bytes", lambda _pid: 100)
    monkeypatch.setattr(execution_runtime, "_scratch_bytes", lambda _path: 0)
    with pytest.raises(TimeoutError, match="deadline"):
        run_bounded_worker((sys.executable, "synthetic-short-worker"),
                           scratch=tmp_path, limits=WorkerLimits(1, 512, 1))


def test_final_scratch_measurement_updates_successful_worker_peak(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import execution_runtime

    class ShortProcess:
        pid = 12345
        returncode = 0
        polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

    process = ShortProcess()
    monkeypatch.setattr(execution_runtime.subprocess, "Popen",
                        lambda *_args, **_kwargs: process)
    monkeypatch.setattr(execution_runtime, "_rss_bytes", lambda _pid: 100)
    scratch_sizes = iter((0, 512 * 1024, 512 * 1024))
    monkeypatch.setattr(execution_runtime, "_scratch_bytes",
                        lambda _path: next(scratch_sizes))
    trace_path = tmp_path / "final-trace.jsonl"
    result = run_bounded_worker((sys.executable, "synthetic-short-worker"),
                                scratch=tmp_path, limits=WorkerLimits(10, 512, 1),
                                trace_path=trace_path)
    assert result.peak_scratch_bytes == 512 * 1024
    assert result.return_code == 0
    trace = [json.loads(line) for line in trace_path.read_text(
        encoding="utf-8").splitlines()]
    assert trace[-1]["event"] == "FINAL"
    assert trace[-1]["scratch_bytes"] == 512 * 1024


def test_outer_worker_requires_initial_ram_and_aborts_on_live_floor(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import execution_runtime

    limits = WorkerLimits(10, 512, 1, 2, 1)
    monkeypatch.setattr(execution_runtime, "_available_ram_bytes", lambda: 0)
    with pytest.raises(MemoryError, match="initial available"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path, limits=limits)
    assert not (tmp_path / "outer-trace.jsonl").exists()

    values = iter((3 * 1024 * 1024, 0))
    monkeypatch.setattr(execution_runtime, "_available_ram_bytes",
                        lambda: next(values))
    with pytest.raises(MemoryError, match="safety floor"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path, limits=limits,
                           trace_path=tmp_path / "outer-trace.jsonl")
    trace = [json.loads(line) for line in (
        tmp_path / "outer-trace.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    assert trace and trace[0]["available_physical_ram_bytes"] == 0


def test_outer_worker_fails_closed_when_available_ram_monitor_breaks(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import execution_runtime

    calls = 0

    def failing_memory_monitor():
        nonlocal calls
        calls += 1
        if calls == 1:
            return 3 * 1024 * 1024
        raise OSError("synthetic memory monitor failure")

    monkeypatch.setattr(execution_runtime, "_available_ram_bytes",
                        failing_memory_monitor)
    with pytest.raises(OSError, match="monitor failure"):
        run_bounded_worker((sys.executable, "-c", "import time; time.sleep(4)"),
                           scratch=tmp_path, limits=WorkerLimits(10, 512, 1, 2, 1))


def test_direct_public_pipeline_call_requires_aggregate_controller(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import approved_pipeline

    monkeypatch.setattr(approved_pipeline, "load_execution_approval",
                        lambda *_args, **_kwargs: object())
    with pytest.raises(PermissionError, match="aggregate controller"):
        execute_approved_research("paysim-v2", tmp_path / "missing.csv",
                                  approval_path=tmp_path / "record.json",
                                  approval_sha256=FILE_SHA,
                                  output_dir=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_dataset_execution_policy_preserves_ulb_and_gates_paysim_ibm(
    monkeypatch,
):
    from fraudguard.benchmark.approved_pipeline import (
        _require_dataset_execution_policy,
    )

    _require_dataset_execution_policy("ulb-creditcard-v3", None)
    with pytest.raises(PermissionError, match="aggregate controller"):
        _require_dataset_execution_policy("paysim-v2", None)
    with pytest.raises(PermissionError, match="IBM AML"):
        _require_dataset_execution_policy("ibm-aml-hi-small-v8", None)
    with pytest.raises(ValueError, match="Unapproved"):
        _require_dataset_execution_policy("unlisted-source", None)
    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_NONCE", "a" * 64)
    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_PID", str(os.getppid()))
    _require_dataset_execution_policy("paysim-v2", "a" * 64)


def test_paysim_controller_accepts_verified_launcher_ancestor(monkeypatch):
    from fraudguard.benchmark import approved_pipeline

    controller_pid = 987_654
    launcher_pid = 876_543
    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_NONCE", "a" * 64)
    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_PID", str(controller_pid))
    monkeypatch.setattr(approved_pipeline.os, "getppid", lambda: launcher_pid)
    parent_chain = (SimpleNamespace(pid=launcher_pid),
                    SimpleNamespace(pid=controller_pid))
    fake_psutil = SimpleNamespace(
        Error=RuntimeError,
        Process=lambda _pid: SimpleNamespace(parents=lambda: parent_chain),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    approved_pipeline._require_dataset_execution_policy("paysim-v2", "a" * 64)


def test_paysim_controller_rejects_unrelated_or_uninspectable_parent(monkeypatch):
    from fraudguard.benchmark import approved_pipeline

    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_NONCE", "a" * 64)
    monkeypatch.setenv("FRAUDGUARD_RESEARCH_CONTROLLER_PID", "987654")
    monkeypatch.setattr(approved_pipeline.os, "getppid", lambda: 876543)
    parent_chain = (SimpleNamespace(pid=876543), SimpleNamespace(pid=765432))
    fake_psutil = SimpleNamespace(
        Error=RuntimeError,
        Process=lambda _pid: SimpleNamespace(parents=lambda: parent_chain),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    with pytest.raises(PermissionError, match="aggregate controller"):
        approved_pipeline._require_dataset_execution_policy("paysim-v2", "a" * 64)

    fake_psutil.Process = lambda _pid: (_ for _ in ()).throw(RuntimeError("missing"))
    with pytest.raises(PermissionError, match="aggregate controller"):
        approved_pipeline._require_dataset_execution_policy("paysim-v2", "a" * 64)


def test_ulb_pipeline_still_reaches_source_gate_and_ibm_stays_blocked(
    tmp_path, monkeypatch,
):
    from fraudguard.benchmark import approved_pipeline

    configs = {family: BoostingRunConfig.model_validate_json((
        ROOT / "configs/benchmark/training" / f"ulb_{family}.v1.json"
    ).read_text(encoding="utf-8")) for family in ("xgboost", "lightgbm")}
    synthetic_scope = SimpleNamespace(
        allowed_models=tuple(configs),
        model_config_ids={family: config.identity for family, config in configs.items()},
        max_workers=2, max_training_seconds=900,
    )
    monkeypatch.setattr(approved_pipeline, "load_execution_approval",
                        lambda *_args, **_kwargs: synthetic_scope)
    monkeypatch.setattr(approved_pipeline.subprocess, "check_output",
                        lambda args, **_kwargs: CODE_SHA if "rev-parse" in args else "")
    with pytest.raises(ValueError, match="source file fingerprint"):
        execute_approved_research("ulb-creditcard-v3", tmp_path / "missing.csv",
                                  approval_path=tmp_path / "synthetic-record.json",
                                  approval_sha256=FILE_SHA,
                                  output_dir=tmp_path / "ulb-output")
    with pytest.raises(PermissionError, match="IBM AML"):
        execute_approved_research("ibm-aml-hi-small-v8",
                                  tmp_path / "missing.csv",
                                  approval_path=tmp_path / "synthetic-record.json",
                                  approval_sha256=FILE_SHA,
                                  output_dir=tmp_path / "ibm-output")
    assert not (tmp_path / "ulb-output").exists()
    assert not (tmp_path / "ibm-output").exists()


@pytest.mark.parametrize("dataset_id", (
    "ulb-creditcard-v3", "paysim-v2", "ibm-aml-hi-small-v8",
))
def test_missing_external_approval_fails_before_dataset_policy(
    dataset_id, tmp_path,
):
    with pytest.raises(FileNotFoundError):
        execute_approved_research(dataset_id, tmp_path / "missing.csv",
                                  approval_path=tmp_path / "missing-approval.json",
                                  approval_sha256=FILE_SHA,
                                  output_dir=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_outer_controller_rejects_nonapproved_record_before_output(tmp_path):
    from fraudguard.benchmark.research_controller import execute_supervised_paysim

    draft = tmp_path / "proposal.json"
    draft.write_text('{"status":"PROPOSED_PENDING_INDEPENDENT_REVIEW"}',
                     encoding="utf-8")
    run_root = ROOT / "data/experiments" / f"test-controller-{tmp_path.name}"
    assert not run_root.exists()
    with pytest.raises(ValueError, match="APPROVED"):
        execute_supervised_paysim(tmp_path / "missing.csv",
                                  approval_path=draft,
                                  approval_sha256=hashlib.sha256(draft.read_bytes()).hexdigest(),
                                  run_root=run_root)
    assert not run_root.exists()


@pytest.mark.parametrize("quality_experiment", [False, True])
def test_outer_controller_keeps_incomplete_marker_on_resource_failure(
    tmp_path, monkeypatch, quality_experiment,
):
    from fraudguard.benchmark import research_controller

    scope = SimpleNamespace(
        private_local_execution=True, kaggle_private_execution=False,
        dataset_id="paysim-v2",
        source_file_sha256=research_controller.PAYSIM_SOURCE_SHA256,
        expected_source_rows=research_controller.PAYSIM_ROWS,
        allowed_models=("xgboost", "lightgbm"),
        max_rss_mb=4096, max_scratch_mb=16384,
        max_training_seconds=900, max_workers=2,
        max_pipeline_seconds=research_controller.MAX_PIPELINE_SECONDS,
    )
    approved_experiments = []

    def load_for_test(*_args, **kwargs):
        approved_experiments.append(kwargs["feature_experiment_id"])
        return scope

    monkeypatch.setattr(research_controller, "load_execution_approval", load_for_test)
    monkeypatch.setattr(research_controller.subprocess, "check_output",
                        lambda args, **_kwargs: CODE_SHA if "rev-parse" in args else "")
    monkeypatch.setattr(research_controller, "run_bounded_worker",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            MemoryError("synthetic aggregate limit exceeded")))
    if quality_experiment:
        monkeypatch.setattr(research_controller, "execution_scoped_awake",
                            nullcontext)
    run_root = ROOT / "data/experiments" / f"test-controller-{uuid.uuid4().hex}"
    try:
        with pytest.raises(MemoryError, match="aggregate limit"):
            research_controller.execute_supervised_paysim(
                tmp_path / "synthetic.csv", approval_path=tmp_path / "record.json",
                approval_sha256=FILE_SHA, run_root=run_root,
                quality_experiment=quality_experiment,
            )
        from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID

        assert approved_experiments == [
            EXPERIMENT_ID if quality_experiment else "baseline-v1"
        ]
        assert json.loads((run_root / "controller-request.json").read_text(
            encoding="utf-8"))["quality_experiment"] is quality_experiment
        assert (run_root / "INCOMPLETE_CONTROLLER").is_file()
        assert "MemoryError" in (run_root / "controller-failure.txt").read_text(
            encoding="utf-8"
        )
        assert not (run_root / "controller-result.json").exists()
    finally:
        if run_root.resolve().is_relative_to((ROOT / "data/experiments").resolve()):
            shutil.rmtree(run_root, ignore_errors=True)


def test_public_native_fit_refuses_missing_approval(tmp_path):
    paths = [tmp_path / f"{name}.npy" for name in
             ("train_x", "train_y", "early_x", "early_y", "validation_x",
              "validation_y")]
    request = NativeFitRequest("xgboost", "cpu", 17, 1, 20, 3, 1.0,
                               ("amount",), *paths, tmp_path / "model.json",
                               tmp_path / "result.json")
    with pytest.raises(PermissionError, match="owner approval"):
        run_native_fit(request, scratch=tmp_path, limits=WorkerLimits(10, 512, 512))
    with pytest.raises(ValueError, match="hyperparameter"):
        NativeFitRequest("xgboost", "cpu", 17, 1, 20, 3, 1.0,
                         ("amount",), *paths, tmp_path / "model.json",
                         tmp_path / "result.json", {"unbounded": 5})


def test_disk_temporal_plan_is_chronological_and_holdout_sealed(tmp_path):
    records = []
    for hour in range(9):
        for label in (0, 1):
            row = 2 + hour * 2 + label
            values = (str(hour * 3600), *("0.1" for _ in range(28)), "10", str(label))
            records.append(adapt_row(DATASET, HEADERS[DATASET], values, FILE_SHA, row))
    path = tmp_path / "features.sqlite3"
    config = ScalableFeatureConfig(DATASET, FILE_SHA)
    with IndexedFeatureStore(path, DATASET, FILE_SHA) as store:
        receipt = store.ingest(records, config, expected_source_rows=18)
        windows = SourceWindowConfig(DATASET, FILE_SHA, 18,
                                     tuple((hour, hour) for hour in range(3, 8)),
                                     (8, 8))
        plan = plan_disk_temporal(store, windows)
        assert plan.record_fingerprint == receipt.record_fingerprint
        assert plan.holdout_sealed
        assert len(plan.folds) == 5
        assert plan.folds[0].fit_window == (0, 1)
        assert plan.folds[0].inner_stop_window == (2, 2)
        assert plan.folds[0].validation_window == (3, 3)
        assert plan.folds[-1].validation_window == (7, 7)
        assert plan.holdout_window == (8, 8)
        assert tuple(store.iter_bucket_rows(8, 8)) == (18, 19)
        assert plan.holdout_support == ClassSupport(1, 1)
        with pytest.raises(ValueError, match="receipt"):
            plan_disk_temporal(store, SourceWindowConfig(DATASET, FILE_SHA, 17,
                windows.validation_windows, windows.holdout_window))
    candidate = load_candidate_window_profile(
        ROOT / "configs/benchmark/windows/ulb.v1.json"
    )
    assert candidate.dataset_id == DATASET and not candidate.execution_approved


def test_public_pipeline_stops_at_pending_dataset_rights_before_reading_source(tmp_path):
    manifest = _manifest().model_copy(update={"license_review": "PENDING"})
    windows = load_candidate_window_profile(
        ROOT / "configs/benchmark/windows/ulb.v1.json"
    )
    record = _approval(manifest).model_copy(update={
        "dataset_manifest_id": manifest.identity,
        "source_file_sha256": windows.source_file_sha256,
        "expected_source_rows": windows.expected_source_rows,
        "split_config_id": windows.identity,
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        ).strip(),
    })
    path = tmp_path / "owner-record.json"
    path.write_text(record.model_dump_json(), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(PermissionError, match="not approved"):
        execute_approved_research(DATASET, tmp_path / "missing.csv",
                                  approval_path=path, approval_sha256=digest,
                                  output_dir=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_indexed_cold_start_matches_reference_without_future_history(tmp_path):
    source = "paysim-v2"
    records = []
    for step, row, origin in ((1, 2, "A"), (2, 3, "B"), (3, 4, "A")):
        values = (str(step), "TRANSFER", "10", origin, "0", "0", "C", "0", "0",
                  str(row % 2), "0")
        records.append(adapt_row(source, HEADERS[source], values, FILE_SHA, row))
    with IndexedFeatureStore(tmp_path / "cold.sqlite3", source, FILE_SHA) as store:
        store.ingest(records, ScalableFeatureConfig(source, FILE_SHA),
                     expected_source_rows=3)
        indexed = TrainingHistoryIndex.from_indexed_metadata(
            source, FILE_SHA, store.iter_bucket_metadata(1, 2),
        )
        reference = TrainingHistoryIndex.from_training(source, FILE_SHA, records[:2])
        assert indexed.classify(records[2]) == reference.classify(records[2])


def test_kaggle_notebooks_remain_unexecuted_and_require_external_record():
    for filename in ("ulb_benchmark.ipynb", "paysim_benchmark.ipynb",
                     "ibm_hi_small_benchmark.ipynb"):
        notebook = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                         if cell["cell_type"] == "code")
        assert "PREFLIGHT_ONLY" in code
        assert "FRAUDGUARD_APPROVAL_SHA256" in code
        assert "execute_approved_research" in code
        assert all(cell.get("execution_count") is None and cell.get("outputs") == []
                   for cell in notebook["cells"] if cell["cell_type"] == "code")
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), filename, "exec")
