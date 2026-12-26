"""Synthetic gates for private PaySim checkpoint recovery; no public fitting."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from fraudguard.benchmark.approval import ExecutionApproval
from fraudguard.benchmark.execution_runtime import WorkerLimits, _check_supervision_timing
from fraudguard.benchmark.recovery_consumption import (
    consume_before_first_fit,
    require_unconsumed,
    validate_consumption,
)
from fraudguard.benchmark.recovery_contract import (
    COMPLETED_PAIRS,
    REMAINING_PAIRS,
    RecoveryExecutionApproval,
    load_recovery_approval,
    recovery_pair_action,
    validate_consolidated_folds,
    validate_recovery_checkpoint,
)
from fraudguard.benchmark.windows_power import execution_scoped_awake

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = "1" * 64
CONFIG_IDS = {"xgboost": "4" * 64, "lightgbm": "5" * 64}
RUN_ID = "paysim_owner_20261225T183911Z_456c4cb5"


def _sha(path: Path) -> dict:
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def synthetic_recovery(tmp_path):
    root = tmp_path / "repo"
    research = root / "data/experiments" / RUN_ID / "research"
    research.mkdir(parents=True)
    old_approval = ExecutionApproval.model_validate({
        "status": "APPROVED", "scope": "RESEARCH_ONLY", "dataset_id": "paysim-v2",
        "code_revision": "a" * 40, "dataset_manifest_id": "2" * 64,
        "source_file_sha256": SOURCE_SHA, "expected_source_rows": 2,
        "split_config_id": "3" * 64, "allowed_models": ("xgboost", "lightgbm"),
        "model_config_ids": CONFIG_IDS, "max_rss_mb": 4096,
        "max_scratch_mb": 16384, "max_training_seconds": 900, "max_workers": 2,
        "owner_approval_reference": "SYNTHETIC_OWNER", "legal_clearance_reference": "SYNTHETIC",
        "acquisition_lineage_reference": "SYNTHETIC", "kaggle_private_execution": False,
        "private_local_execution": True,
    })
    original_approval = tmp_path / "PAYSIM_ExecutionApproval_OWNER_REVIEW_5099e7c.json"
    original_approval.write_text(old_approval.model_dump_json(), encoding="utf-8")
    files = {}
    for fold in (1, 2):
        folder = research / f"fold-{fold}"
        folder.mkdir()
        names = ["preprocessing.json"]
        for family, suffix in (("xgboost", ".json"), ("lightgbm", ".txt")):
            names.extend((f"{family}{suffix}", f"{family}-result.json",
                          f"{family}-outer-validation.jsonl"))
        for name in names:
            path = folder / name
            if name == "preprocessing.json":
                path.write_text(json.dumps({
                    "columns": [{"fill": 0.0, "mean": 0.0,
                                 "name": "amount", "scale": 1.0}],
                    "fit_window": (1, 96 if fold == 1 else 212),
                    "schema": {"transformed_feature_count": 1,
                               "transformed_feature_names": ("amount",)},
                }, sort_keys=True), encoding="utf-8")
            else:
                path.write_text(f"synthetic {fold} {name}", encoding="utf-8")
            files[f"fold-{fold}/{name}"] = _sha(path)
    database = research / "features.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE record_meta (source_row INTEGER, bucket INTEGER)")
        db.executemany("INSERT INTO record_meta VALUES (?, ?)", ((2, 1), (3, 2)))
        db.execute("CREATE TABLE exclusion_row (source_row INTEGER)")
        db.execute("CREATE TABLE source_provenance (dataset_id TEXT, source_sha256 TEXT)")
        db.execute("INSERT INTO source_provenance VALUES (?, ?)",
                   ("paysim-v2", SOURCE_SHA))
    files["features.sqlite3"] = _sha(database)
    old_run = research.parent
    controller_marker = old_run / "INCOMPLETE_CONTROLLER"
    research_marker = research / "INCOMPLETE_RUN"
    controller_marker.write_text("incomplete", encoding="utf-8")
    research_marker.write_text("incomplete", encoding="utf-8")
    lock_dir = root / "data/experiments/.locks"
    lock_dir.mkdir()
    lock = lock_dir / f"paysim-v2-{SOURCE_SHA}.lock"
    lock.write_text(json.dumps({"execution_id": "c" * 32,
                                "pid": 987654321, "output_dir": str(research)}),
                    encoding="utf-8")
    checkpoint_payload = {
        "version": "1", "status": "INCOMPLETE_VERIFIED_NOT_APPROVED",
        "original_run_id": RUN_ID, "original_execution_id": "c" * 32,
        "original_worker_pid": 987654321, "original_code_revision": "a" * 40,
        "original_approval_sha256": _sha(original_approval)["sha256"],
        "dataset_id": "paysim-v2", "source_file_sha256": SOURCE_SHA,
        "expected_source_rows": 2, "dataset_manifest_id": "2" * 64,
        "split_config_id": "3" * 64, "model_config_ids": CONFIG_IDS,
        "record_fingerprint": "6" * 64, "exclusion_fingerprint": "7" * 64,
        "temporal_plan_identity": "8" * 64,
        "completed_pairs": [pair.model_dump() for pair in COMPLETED_PAIRS],
        "files": files, "lock": _sha(lock),
        "controller_incomplete": _sha(controller_marker),
        "research_incomplete": _sha(research_marker),
    }
    checkpoint = root / "checkpoint.json"
    checkpoint.write_text(json.dumps(checkpoint_payload), encoding="utf-8")
    approval_payload = {**old_approval.model_dump(),
                        "code_revision": "b" * 40,
                        "recovery_version": "1",
                        "original_code_revision": "a" * 40,
                        "original_approval_sha256": _sha(original_approval)["sha256"],
                        "original_run_id": RUN_ID,
                        "original_execution_id": "c" * 32,
                        "checkpoint_manifest_sha256": _sha(checkpoint)["sha256"],
                        "completed_pairs": tuple(COMPLETED_PAIRS),
                        "remaining_pairs": tuple(REMAINING_PAIRS),
                        "max_aggregate_rss_mb": 5120,
                        "min_initial_available_ram_mb": 6144,
                        "min_available_ram_mb": 1024,
                        "max_total_seconds": 14400,
                        "max_supervision_gap_seconds": 30,
                        "owner_recovery_reference": "SYNTHETIC_RECOVERY_OWNER"}
    approval = RecoveryExecutionApproval.model_validate(approval_payload)
    return root, research, checkpoint, approval


def test_verified_two_fold_checkpoint_and_six_fit_selection(synthetic_recovery):
    root, _research, checkpoint, approval = synthetic_recovery
    validated = validate_recovery_checkpoint(root, checkpoint, approval,
                                             process_exists=lambda _pid: False,
                                             related_process_commands=lambda: ())
    assert validated.completed_pairs == COMPLETED_PAIRS
    actions = [recovery_pair_action(fold, family, approval)
               for fold in range(1, 6) for family in ("xgboost", "lightgbm")]
    assert actions.count("REUSE") == 4
    assert actions.count("FIT") == 6
    with pytest.raises(ValidationError):
        recovery_pair_action(6, "xgboost", approval)


def test_recovery_approval_consumed_once_with_exact_run_binding(synthetic_recovery):
    root, _research, _checkpoint, approval = synthetic_recovery
    digest = "9" * 64
    output = root / "data/experiments/new-recovery/research"
    require_unconsumed(root, digest)
    assert not (root / "data/experiments/.execution_authorizations").exists()
    receipt = consume_before_first_fit(root, digest, approval,
                                       execution_id="d" * 32, output_dir=output)
    assert validate_consumption(root, digest, approval,
                                execution_id="d" * 32, output_dir=output) == receipt
    content = json.loads(receipt.read_text(encoding="utf-8"))
    assert content["approval_sha256"] == digest
    assert content["original_run_id"] == approval.original_run_id
    assert content["original_code_revision"] == approval.original_code_revision
    assert content["original_execution_id"] == approval.original_execution_id
    assert content["original_approval_sha256"] == approval.original_approval_sha256
    assert content["checkpoint_manifest_sha256"] == approval.checkpoint_manifest_sha256
    assert content["authorized_new_pairs"] == [
        pair.model_dump() for pair in REMAINING_PAIRS
    ]
    with pytest.raises(PermissionError, match="consumed"):
        require_unconsumed(root, digest)
    with pytest.raises(PermissionError, match="consumed"):
        consume_before_first_fit(root, digest, approval,
                                 execution_id="e" * 32,
                                 output_dir=root / "data/experiments/another/research")
    with pytest.raises(PermissionError, match="identity"):
        validate_consumption(root, digest, approval,
                             execution_id="e" * 32, output_dir=output)


def test_concurrent_recovery_consumption_has_one_winner(synthetic_recovery):
    root, _research, _checkpoint, approval = synthetic_recovery
    digest = "8" * 64
    output = root / "data/experiments/new-recovery/research"
    def attempt(index):
        try:
            consume_before_first_fit(root, digest, approval,
                                     execution_id=f"{index:032x}", output_dir=output)
            return "CONSUMED"
        except PermissionError:
            return "REJECTED"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, (1, 2)))
    assert sorted(outcomes) == ["CONSUMED", "REJECTED"]
    assert len(list((root / "data/experiments/.execution_authorizations")
                    .glob("*.json"))) == 1


def test_corrupted_completed_artifact_and_active_old_lock_fail_closed(synthetic_recovery):
    root, research, checkpoint, approval = synthetic_recovery
    with pytest.raises(PermissionError, match="active"):
        validate_recovery_checkpoint(root, checkpoint, approval,
                                     process_exists=lambda _pid: True,
                                     related_process_commands=lambda: ())
    model = research / "fold-1/xgboost.json"
    model.write_text("corrupted", encoding="utf-8")
    with pytest.raises(PermissionError, match="artifact"):
        validate_recovery_checkpoint(root, checkpoint, approval,
                                     process_exists=lambda _pid: False,
                                     related_process_commands=lambda: ())


def test_incompatible_scope_duplicate_pair_and_missing_marker_fail_closed(
    synthetic_recovery,
):
    root, research, checkpoint, approval = synthetic_recovery
    incompatible = approval.model_copy(update={"model_config_ids": {
        "xgboost": "9" * 64, "lightgbm": "5" * 64,
    }})
    with pytest.raises(PermissionError, match="identity"):
        validate_recovery_checkpoint(root, checkpoint, incompatible,
                                     process_exists=lambda _pid: False,
                                     related_process_commands=lambda: ())
    payload = approval.model_dump()
    payload["remaining_pairs"] = (REMAINING_PAIRS[0], *REMAINING_PAIRS[:-1])
    with pytest.raises(ValidationError, match="six-fit"):
        RecoveryExecutionApproval.model_validate(payload)
    (research / "INCOMPLETE_RUN").unlink()
    with pytest.raises(PermissionError, match="active"):
        validate_recovery_checkpoint(root, checkpoint, approval,
                                     process_exists=lambda _pid: False,
                                     related_process_commands=lambda: ())


def test_partial_checkpoint_cannot_claim_completed_fit(synthetic_recovery):
    _root, _research, checkpoint, _approval = synthetic_recovery
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    del payload["files"]["fold-2/lightgbm-outer-validation.jsonl"]
    from fraudguard.benchmark.recovery_contract import RecoveryCheckpoint

    with pytest.raises(ValidationError, match="Incompatible or incomplete"):
        RecoveryCheckpoint.model_validate_json(json.dumps(payload))


def test_external_recovery_approval_requires_exact_digest_and_revision(
    synthetic_recovery,
):
    _root, _research, checkpoint, approval = synthetic_recovery
    record = checkpoint.parent / "recovery-approval.json"
    record.write_text(approval.model_dump_json(), encoding="utf-8")
    manifest = SimpleNamespace(identity=approval.dataset_manifest_id,
                               license_review="APPROVED")
    windows = SimpleNamespace(identity=approval.split_config_id,
                              source_file_sha256=approval.source_file_sha256,
                              expected_source_rows=approval.expected_source_rows)
    configs = {name: SimpleNamespace(identity=identity)
               for name, identity in approval.model_config_ids.items()}
    digest = _sha(record)["sha256"]
    assert load_recovery_approval(
        record, expected_sha256=digest, manifest=manifest, windows=windows,
        configs=configs, code_revision=approval.code_revision,
        checkpoint_sha256=approval.checkpoint_manifest_sha256,
    ) == approval
    with pytest.raises(PermissionError, match="digest"):
        load_recovery_approval(record, expected_sha256="0" * 64,
                               manifest=manifest, windows=windows, configs=configs,
                               code_revision=approval.code_revision,
                               checkpoint_sha256=approval.checkpoint_manifest_sha256)
    with pytest.raises(PermissionError, match="identity"):
        load_recovery_approval(record, expected_sha256=digest,
                               manifest=manifest, windows=windows, configs=configs,
                               code_revision="d" * 40,
                               checkpoint_sha256=approval.checkpoint_manifest_sha256)


def test_consolidated_report_rejects_missing_and_wrong_provenance():
    folds = [{"number": number, "models": {
        family: {"provenance": "ORIGINAL_VERIFIED" if number <= 2
                 else "RECOVERY_NEW_FIT"}
        for family in ("xgboost", "lightgbm")}}
        for number in range(1, 6)]
    validate_consolidated_folds(folds, completed=COMPLETED_PAIRS,
                                remaining=REMAINING_PAIRS)
    with pytest.raises(ValueError, match="five-fold"):
        validate_consolidated_folds(folds[:-1], completed=COMPLETED_PAIRS,
                                    remaining=REMAINING_PAIRS)
    folds[2]["models"]["xgboost"]["provenance"] = "ORIGINAL_VERIFIED"
    with pytest.raises(ValueError, match="provenance"):
        validate_consolidated_folds(folds, completed=COMPLETED_PAIRS,
                                    remaining=REMAINING_PAIRS)
    folds[2]["models"]["xgboost"]["provenance"] = "RECOVERY_NEW_FIT"
    folds[1]["number"] = 1
    with pytest.raises(ValueError, match="five-fold"):
        validate_consolidated_folds(folds, completed=COMPLETED_PAIRS,
                                    remaining=REMAINING_PAIRS)


def test_rebuilt_recovery_plan_rejects_holdout_overlap(synthetic_recovery):
    from fraudguard.benchmark.recovery_contract import RecoveryCheckpoint
    from fraudguard.benchmark.recovery_pipeline import _validate_rebuilt_plan

    _root, _research, checkpoint_path, _approval = synthetic_recovery
    checkpoint = RecoveryCheckpoint.model_validate_json(checkpoint_path.read_bytes())
    receipt = SimpleNamespace(record_fingerprint=checkpoint.record_fingerprint,
                              exclusion_fingerprint=checkpoint.exclusion_fingerprint)
    windows = SimpleNamespace(holdout_window=(638, 743))
    folds = tuple(SimpleNamespace(validation_window=(n, n)) for n in range(5))
    plan = SimpleNamespace(identity=checkpoint.temporal_plan_identity,
                           holdout_window=windows.holdout_window,
                           holdout_sealed=True, folds=folds)
    _validate_rebuilt_plan(receipt, plan, windows, checkpoint)
    bad_folds = (*folds[:-1], SimpleNamespace(validation_window=(638, 638)))
    bad_plan = SimpleNamespace(**{**vars(plan), "folds": bad_folds})
    with pytest.raises(PermissionError, match="holdout"):
        _validate_rebuilt_plan(receipt, bad_plan, windows, checkpoint)


def test_recovery_supervision_gap_and_deadline_remain_hard_limits():
    limits = WorkerLimits(14400, 5120, 16384, 6144, 1024, 30)
    _check_supervision_timing(120.0, 1.0, limits)
    with pytest.raises(RuntimeError, match="sampling gap"):
        _check_supervision_timing(120.0, 31.0, limits)
    with pytest.raises(TimeoutError, match="deadline"):
        _check_supervision_timing(14401.0, 31.0, limits)


class _FakeApiCall:
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, *args):
        return self.callback(*args)


def test_execution_scoped_power_request_restores_on_failure():
    import ctypes

    from fraudguard.benchmark.windows_power import _SystemPowerStatus

    calls = []
    def status(pointer):
        ctypes.cast(pointer, ctypes.POINTER(_SystemPowerStatus)).contents.ACLineStatus = 1
        return 1
    kernel = SimpleNamespace(
        GetSystemPowerStatus=_FakeApiCall(status),
        SetThreadExecutionState=_FakeApiCall(lambda flags: calls.append(flags) or 1),
    )
    with pytest.raises(ValueError, match="synthetic"):
        with execution_scoped_awake(platform="nt", kernel=kernel):
            raise ValueError("synthetic")
    assert calls == [0x80000001, 0x80000000]


def test_recovery_rejects_unverified_ac_power():
    import ctypes

    from fraudguard.benchmark.windows_power import _SystemPowerStatus

    calls = []
    def status(pointer):
        ctypes.cast(pointer, ctypes.POINTER(_SystemPowerStatus)).contents.ACLineStatus = 0
        return 1
    kernel = SimpleNamespace(
        GetSystemPowerStatus=_FakeApiCall(status),
        SetThreadExecutionState=_FakeApiCall(lambda flags: calls.append(flags) or 1),
    )
    with pytest.raises(RuntimeError, match="AC power"):
        with execution_scoped_awake(platform="nt", kernel=kernel):
            pass
    assert not calls


def test_failed_recovery_controller_preserves_incomplete_marker(tmp_path, monkeypatch):
    from fraudguard.benchmark import recovery_controller

    scope = SimpleNamespace(
        source_file_sha256="16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b",
        max_total_seconds=14400, max_aggregate_rss_mb=5120, max_scratch_mb=16384,
        min_initial_available_ram_mb=6144, min_available_ram_mb=1024,
        max_supervision_gap_seconds=30,
    )
    monkeypatch.setattr(recovery_controller, "load_recovery_approval",
                        lambda *_args, **_kwargs: scope)
    monkeypatch.setattr(recovery_controller, "validate_recovery_checkpoint",
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(recovery_controller, "sha256_file",
                        lambda *_args, **_kwargs: scope.source_file_sha256)
    monkeypatch.setattr(recovery_controller.subprocess, "check_output",
                        lambda args, **_kwargs: "b" * 40 if "rev-parse" in args else "")
    monkeypatch.setattr(recovery_controller, "execution_scoped_awake", nullcontext)
    monkeypatch.setattr(recovery_controller, "run_bounded_worker",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            RuntimeError("synthetic resource failure")))
    source = tmp_path / "PS_20174392719_1491204439457_log.csv"
    source.write_text("synthetic", encoding="utf-8")
    run_root = (ROOT / "data/experiments" /
                f"test-recovery-{uuid4().hex}")
    try:
        with pytest.raises(RuntimeError, match="resource failure"):
            recovery_controller.execute_supervised_paysim_recovery(
                source, approval_path=tmp_path / "approval.json",
                approval_sha256="0" * 64,
                checkpoint_path=tmp_path / "checkpoint.json", run_root=run_root,
            )
        assert (run_root / "INCOMPLETE_CONTROLLER").is_file()
        assert "resource failure" in (run_root / "controller-failure.txt")\
            .read_text(encoding="utf-8")
        assert not (run_root / "controller-result.json").exists()
    finally:
        if run_root.resolve().is_relative_to((ROOT / "data/experiments").resolve()):
            import shutil

            shutil.rmtree(run_root, ignore_errors=True)


@pytest.mark.parametrize("fail_first_fit", (False, True))
def test_recovery_pipeline_reuses_four_pairs_and_consumes_before_new_fit(
    synthetic_recovery, tmp_path, monkeypatch, fail_first_fit,
):
    from dataclasses import asdict

    from fraudguard.benchmark import recovery_pipeline
    from fraudguard.benchmark.disk_temporal import DiskFold, DiskTemporalPlan
    from fraudguard.benchmark.execution_runtime import WorkerResult
    from fraudguard.benchmark.indexed_store import ClassSupport, IngestReceipt
    from fraudguard.benchmark.native_runner import NativeRunResult
    from fraudguard.benchmark.preprocessing import FittedPreprocessor, NumericColumn
    from fraudguard.benchmark.recovery_contract import RecoveryCheckpoint

    root, original, checkpoint_path, _approval_record = synthetic_recovery

    checkpoint = RecoveryCheckpoint.model_validate_json(checkpoint_path.read_bytes())
    windows = SimpleNamespace(
        identity=checkpoint.split_config_id, source_file_sha256=SOURCE_SHA,
        expected_source_rows=2,
        validation_windows=((108, 213), (214, 319), (320, 425),
                            (426, 531), (532, 637)),
        holdout_window=(638, 743),
    )
    support = ClassSupport(1, 1)
    folds = tuple(DiskFold(number, (1, 96 if number == 1 else
                                  212 if number == 2 else 300 + number),
                           (97, 99), window, None, support, support, support)
                  for number, window in enumerate(windows.validation_windows, start=1))
    plan = DiskTemporalPlan(checkpoint.temporal_plan_identity, "paysim-v2",
                            SOURCE_SHA, checkpoint.record_fingerprint,
                            checkpoint.exclusion_fingerprint, windows.identity,
                            folds, windows.holdout_window, support)
    receipt = IngestReceipt("paysim-v2", SOURCE_SHA, 2, 0,
                            checkpoint.expected_source_rows,
                            checkpoint.record_fingerprint,
                            checkpoint.exclusion_fingerprint)
    class FakeStore:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def ingest(self, *_args, **_kwargs):
            return receipt

        def iter_bucket_rows(self, *_args):
            return iter((2, 3))

        def label_for_row(self, row):
            return row - 2

        def iter_bucket_metadata(self, *_args):
            return iter(((2, 100, 0, ("a", "b")),
                         (3, 100, 1, ("a", "b"))))

        def exclusion_counts(self):
            return {}

    class FakeSupervisor:
        execution_id = "d" * 32

        def __init__(self, *_args):
            pass

        def acquire(self):
            pass

        def start(self):
            pass

        def finish(self, _error=None):
            pass

    def fitted_for_call(*_args, **_kwargs):
        number = len(fitted_calls) + 1
        fitted_calls.append(number)
        payload = json.loads((original / f"fold-{min(number, 2)}/preprocessing.json")
                             .read_text(encoding="utf-8"))
        columns = tuple(NumericColumn(item["name"], item["fill"], item["mean"],
                                      item["scale"]) for item in payload["columns"])
        return FittedPreprocessor((), columns)

    def fake_matrix(_store, fitted, _rows, *, role, output_dir, **_kwargs):
        return SimpleNamespace(role=role, positive=1, negative=1,
                               x_path=output_dir / f"{role}_x.npy",
                               y_path=output_dir / f"{role}_y.npy",
                               source_row_sha256="6" * 64,
                               feature_names=fitted.feature_names)

    fit_calls = []
    def fake_native(request, **_kwargs):
        fit_calls.append((int(request.model_path.parent.name.split("-")[1]),
                          request.family))
        if fail_first_fit:
            raise RuntimeError("synthetic native failure")
        request.model_path.write_text("m", encoding="utf-8")
        return NativeRunResult({
            "class_support": {role: {"positive": 1, "negative": 1}
                              for role in ("train", "inner_stop", "outer_validation")},
            "validation_probabilities": (0.2, 0.8),
            "validation_metrics": {"average_precision": 0.5},
            "model_bytes": 1, "best_iteration": 1,
        }, WorkerResult(1.0, 100, 100, 0))

    def fake_completed(_checkpoint, _old_fold, _new_fold, _family, *_args):
        return {"provenance": "ORIGINAL_VERIFIED",
                "validation_metrics": {"average_precision": 0.5}}

    approval = SimpleNamespace(
        source_file_sha256=SOURCE_SHA,
        expected_source_rows=checkpoint.expected_source_rows,
        max_scratch_mb=16384, max_training_seconds=900, max_rss_mb=4096,
        remaining_pairs=REMAINING_PAIRS, completed_pairs=COMPLETED_PAIRS,
        checkpoint_manifest_sha256="9" * 64,
        original_run_id=checkpoint.original_run_id,
        original_code_revision=checkpoint.original_code_revision,
        original_execution_id=checkpoint.original_execution_id,
        original_approval_sha256=checkpoint.original_approval_sha256,
        code_revision="b" * 40,
    )
    fitted_calls = []
    config_root = root / "configs"
    (config_root / "datasets/manifests").mkdir(parents=True)
    (config_root / "benchmark/windows").mkdir(parents=True)
    (config_root / "benchmark/training").mkdir(parents=True)
    (config_root / "datasets/manifests/paysim-v2.json").write_text("{}")
    (config_root / "benchmark/windows/paysim.v1.json").write_text("{}")
    for family in ("xgboost", "lightgbm"):
        (config_root / "benchmark/training" / f"paysim_{family}.v1.json")\
            .write_text("{}")
    fake_manifest = SimpleNamespace(
        identity=checkpoint.dataset_manifest_id,
        file_sha256={"PS_20174392719_1491204439457_log.csv": SOURCE_SHA},
    )
    monkeypatch.setattr(recovery_pipeline, "DatasetManifest",
                        SimpleNamespace(model_validate_json=lambda _raw: fake_manifest))
    monkeypatch.setattr(recovery_pipeline, "load_candidate_window_profile",
                        lambda _path: windows)
    configs = iter(SimpleNamespace(
        identity=CONFIG_IDS[family], hyperparameters={"n_estimators": 10},
        class_weight="training_ratio", device="cpu", seed=17,
        max_workers=2, max_training_seconds=900, early_stopping_rounds=3,
    ) for family in ("xgboost", "lightgbm"))
    monkeypatch.setattr(recovery_pipeline, "BoostingRunConfig",
                        SimpleNamespace(model_validate_json=lambda _raw: next(configs)))
    monkeypatch.setattr(recovery_pipeline, "load_recovery_approval",
                        lambda *_args, **_kwargs: approval)
    monkeypatch.setattr(recovery_pipeline, "validate_recovery_checkpoint",
                        lambda *_args, **_kwargs: checkpoint)
    monkeypatch.setattr(recovery_pipeline, "_require_dataset_execution_policy",
                        lambda *_args: None)
    monkeypatch.setattr(recovery_pipeline, "sha256_file",
                        lambda path: SOURCE_SHA if path in (source, checkpoint_path)
                        else _sha(path)["sha256"])
    monkeypatch.setattr(recovery_pipeline.subprocess, "check_output",
                        lambda args, **_kwargs: "b" * 40 if "rev-parse" in args else "")
    monkeypatch.setattr(recovery_pipeline, "IndexedFeatureStore", FakeStore)
    monkeypatch.setattr(recovery_pipeline, "ResearchRunSupervisor", FakeSupervisor)
    monkeypatch.setattr(recovery_pipeline, "plan_disk_temporal",
                        lambda *_args: plan)
    monkeypatch.setattr(recovery_pipeline, "fit_for_rows_indexed", fitted_for_call)
    monkeypatch.setattr(recovery_pipeline, "materialize_partition", fake_matrix)
    monkeypatch.setattr(recovery_pipeline, "run_native_fit", fake_native)
    monkeypatch.setattr(recovery_pipeline, "_completed_pair_report", fake_completed)
    monkeypatch.setattr(recovery_pipeline, "write_outer_predictions",
                        lambda *_args, **_kwargs: {"sha256": "8" * 64, "rows": 2})
    monkeypatch.setattr(recovery_pipeline.TrainingHistoryIndex,
                        "from_indexed_metadata", lambda *_args: SimpleNamespace(
                            classify_identity=lambda *_args: SimpleNamespace(
                                cohorts=("OBSERVED",))))
    monkeypatch.setattr(recovery_pipeline, "evaluate_cohorts",
                        lambda *_args: {})
    source = tmp_path / "PS_20174392719_1491204439457_log.csv"
    source.write_text("synthetic", encoding="utf-8")
    run_root = root / "data/experiments" / f"test-recovery-integration-{uuid4().hex}"
    output = run_root / "research"
    run_root.mkdir()
    try:
        def execute():
            return recovery_pipeline._execute_recovery(
                root,
                source, approval_path=tmp_path / "approval.json",
                approval_sha256="0" * 64, checkpoint_path=checkpoint_path,
                output_dir=output, python_executable=Path(__file__),
                _controller_nonce="a" * 64,
            )
        if fail_first_fit:
            with pytest.raises(RuntimeError, match="synthetic native failure"):
                execute()
            assert fit_calls == [(3, "xgboost")]
            assert (output / "INCOMPLETE_RUN").is_file()
            assert not (output / "research-report.json").exists()
            with pytest.raises(PermissionError, match="consumed"):
                require_unconsumed(root, "0" * 64)
            return
        result = execute()
        assert len(result["folds"]) == 5
        assert set(fit_calls) == {(fold, family) for fold in (3, 4, 5)
                                  for family in ("xgboost", "lightgbm")}
        assert len(fit_calls) == 6
        assert not result["holdout_evaluated"]
        assert (output / "research-report.json").is_file()
        assert not (output / "INCOMPLETE_RUN").exists()
        assert (original / "INCOMPLETE_RUN").is_file()
        receipt = (root / "data/experiments/.execution_authorizations" /
                   f"paysim-recovery-{'0' * 64}.json")
        assert receipt.is_file()
        assert json.loads(receipt.read_text(encoding="utf-8"))[
            "new_execution_id"] == "d" * 32
        assert asdict(plan)["holdout_sealed"]
    finally:
        if run_root.resolve().is_relative_to((root / "data/experiments").resolve()):
            import shutil

            shutil.rmtree(run_root, ignore_errors=True)
