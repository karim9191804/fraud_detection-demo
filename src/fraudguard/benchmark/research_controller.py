"""Fail-closed whole-pipeline controller for private PaySim research execution.

The aggregate policy is proposed for owner approval. A final, externally supplied
ExecutionApproval and digest are still required before this entry point can run.
"""

import json
import os
import secrets
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from fraudguard.benchmark.approval import load_execution_approval
from fraudguard.benchmark.approved_pipeline import execute_approved_research
from fraudguard.benchmark.disk_temporal import load_candidate_window_profile
from fraudguard.benchmark.execution_runtime import WorkerLimits, run_bounded_worker
from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID, FAMILIES
from fraudguard.benchmark.quality_checkpoint import load_quality_checkpoint
from fraudguard.benchmark.quality_consumption import (
    require_quality_unconsumed,
    validate_quality_consumption,
)
from fraudguard.benchmark.windows_power import execution_scoped_awake
from fraudguard.datasets.manifest import DatasetManifest, sha256_file

AGGREGATE_RSS_MB = 5120
INITIAL_AVAILABLE_RAM_MB = 6144
MIN_AVAILABLE_RAM_MB = 1024
MAX_PIPELINE_SECONDS = 14400
PAYSIM_SOURCE_SHA256 = "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"
PAYSIM_ROWS = 6_362_620


def execute_supervised_paysim(source: Path, *, approval_path: Path,
                              approval_sha256: str, run_root: Path,
                              python_executable: Path = Path(sys.executable),
                              quality_experiment: bool = False,
                              quality_recovery_checkpoint_path: Path | None = None,
                              feature_store_reuse_path: Path | None = None,
                              feature_store_reuse_sha256: str | None = None,
                              ) -> dict:
    """Enforce an aggregate guard around the existing approved pipeline."""
    root = Path(__file__).resolve().parents[3]
    private_root = root / "data/experiments"
    if (type(quality_experiment) is not bool
        or (quality_recovery_checkpoint_path is not None and not quality_experiment)
        or (feature_store_reuse_path is None) !=
        (feature_store_reuse_sha256 is None)
        or (feature_store_reuse_path is not None and not quality_experiment)):
        raise ValueError("Invalid PaySim experiment mode")
    experiment_id = EXPERIMENT_ID if quality_experiment else "baseline-v1"
    recovery_sha = (sha256_file(quality_recovery_checkpoint_path)
                    if quality_recovery_checkpoint_path is not None else None)
    if (not run_root.resolve().is_relative_to(private_root.resolve())
        or run_root.exists() or not python_executable.is_file()
        or (feature_store_reuse_path is not None and
            not feature_store_reuse_path.resolve().is_relative_to(
                private_root.resolve()))):
        raise ValueError("A fresh private PaySim run directory and runtime are required")
    manifest = DatasetManifest.model_validate_json(
        (root / "configs/datasets/manifests/paysim-v2.json").read_text(encoding="utf-8")
    )
    windows = load_candidate_window_profile(
        root / "configs/benchmark/windows/paysim.v1.json"
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=root, text=True).strip()
    approval = load_execution_approval(
        approval_path, expected_record_sha256=approval_sha256,
        manifest=manifest, code_revision=revision,
        split_config_id=windows.identity,
        source_file_sha256=windows.source_file_sha256,
        expected_source_rows=windows.expected_source_rows,
        feature_experiment_id=experiment_id,
        feature_store_reuse_sha256=feature_store_reuse_sha256,
        quality_recovery_checkpoint_sha256=recovery_sha,
    )
    if quality_experiment:
        require_quality_unconsumed(root, approval_sha256)
    checkpoint = None
    if quality_recovery_checkpoint_path is not None:
        checkpoint = load_quality_checkpoint(
            quality_recovery_checkpoint_path, expected_sha256=recovery_sha,
            private_root=private_root, source_sha256=windows.source_file_sha256,
            code_revision=revision,
        )
        if approval.quality_original_approval_sha256 != checkpoint["approval_sha256"]:
            raise PermissionError("Quality recovery authorization lacks original digest")
    if (not approval.private_local_execution or approval.kaggle_private_execution
        or approval.dataset_id != "paysim-v2"
        or approval.source_file_sha256 != PAYSIM_SOURCE_SHA256
        or approval.expected_source_rows != PAYSIM_ROWS
        or (tuple(approval.allowed_models) != ("xgboost", "lightgbm")
            if quality_experiment else
            set(approval.allowed_models) != {"xgboost", "lightgbm"})
        or len(windows.validation_windows) != 5
        or approval.max_rss_mb != 4096 or approval.max_scratch_mb != 16384
        or approval.max_training_seconds != 900 or approval.max_workers != 2
        or (not quality_experiment and
            approval.max_pipeline_seconds != MAX_PIPELINE_SECONDS)):
        raise PermissionError("PaySim owner scope or five-fold plan changed")
    if subprocess.check_output(["git", "status", "--porcelain",
                                "--untracked-files=no"],
                               cwd=root, text=True).strip():
        raise PermissionError("Approved research requires a clean code revision")
    external_store_bytes = (
        (feature_store_reuse_path.parent / "features.sqlite3").stat().st_size
        if feature_store_reuse_path is not None else 0
    )
    if external_store_bytes >= approval.max_scratch_mb * 1024 * 1024:
        raise RuntimeError("Reused Feature Store consumes approved scratch budget")

    run_root.mkdir(parents=True)
    incomplete = run_root / "INCOMPLETE_CONTROLLER"
    incomplete.write_text("Aggregate research supervision incomplete.\n",
                          encoding="utf-8")
    request_path = run_root / "controller-request.json"
    nonce = secrets.token_hex(32)
    request_path.write_text(json.dumps({
        "source": str(source.resolve()),
        "approval_path": str(approval_path.resolve()),
        "approval_sha256": approval_sha256,
        "output_dir": str(run_root / "research"),
        "nonce": nonce,
        "quality_experiment": quality_experiment,
        "feature_store_reuse_path": (
            str(feature_store_reuse_path.resolve())
            if feature_store_reuse_path is not None else None),
        "feature_store_reuse_sha256": feature_store_reuse_sha256,
        "quality_recovery_checkpoint_path": (
            str(quality_recovery_checkpoint_path.resolve())
            if quality_recovery_checkpoint_path is not None else None),
    }, sort_keys=True), encoding="utf-8")
    environment = dict(os.environ)
    environment["FRAUDGUARD_RESEARCH_CONTROLLER_NONCE"] = nonce
    environment["FRAUDGUARD_RESEARCH_CONTROLLER_PID"] = str(os.getpid())
    source_root = str(root / "src")
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
    limits = WorkerLimits(approval.max_pipeline_seconds, AGGREGATE_RSS_MB,
                          approval.max_scratch_mb, INITIAL_AVAILABLE_RAM_MB,
                          MIN_AVAILABLE_RAM_MB, 30 if quality_experiment else 0)
    try:
        with (execution_scoped_awake() if quality_experiment else nullcontext()):
            measured = run_bounded_worker(
                (str(python_executable), "-m", "fraudguard.benchmark.research_controller",
                 "--child", str(request_path)),
                scratch=run_root, limits=limits, environment=environment,
                external_scratch_bytes=external_store_bytes,
                log_path=run_root / "controller-worker.log",
                trace_path=run_root / "controller-resource-trace.jsonl",
                require_process_tree=True,
            )
        report_path = run_root / "research/research-report.json"
        if (not report_path.is_file()
            or (run_root / "research/INCOMPLETE_RUN").exists()):
            raise RuntimeError("Controlled pipeline did not publish a complete report")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("dataset_id") != "paysim-v2"
            or len(report.get("folds", ())) != 5
            or report.get("holdout_evaluated") is not False
            or report.get("feature_experiment_id") != experiment_id
            or report.get("feature_store_reuse_sha256") !=
            feature_store_reuse_sha256
            or report.get("quality_recovery_checkpoint_sha256") != recovery_sha):
            raise RuntimeError("Controlled PaySim report violates approved scope")
        if quality_experiment and any(
            set(fold.get("families", ())) != {item.name for item in FAMILIES}
            or any(set(fold["families"][item.name]["models"])
                   != {"xgboost", "lightgbm"} for item in FAMILIES)
            for fold in report["folds"]
        ):
            raise RuntimeError("Controlled quality experiment is incomplete")
        if quality_experiment:
            validate_quality_consumption(
                root, approval_sha256, approval,
                execution_id=report["execution_id"],
                output_dir=run_root / "research",
            )
        resources = {"policy": {"aggregate_rss_mb": AGGREGATE_RSS_MB,
                                "initial_available_ram_mb": INITIAL_AVAILABLE_RAM_MB,
                                "min_available_ram_mb": MIN_AVAILABLE_RAM_MB,
                                "scratch_mb": approval.max_scratch_mb,
                                "external_store_bytes_in_scratch": external_store_bytes,
                                "pipeline_seconds": approval.max_pipeline_seconds},
                     "measured": asdict(measured), "code_revision": revision}
        (run_root / "controller-result.json").write_text(
            json.dumps(resources, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        incomplete.unlink()
        return {"report": report, "controller": resources}
    except BaseException as error:
        (run_root / "controller-failure.txt").write_text(
            f"{type(error).__name__}: {error}\n", encoding="utf-8"
        )
        raise


def _child(request_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    execute_approved_research(
        "paysim-v2", Path(request["source"]),
        approval_path=Path(request["approval_path"]),
        approval_sha256=request["approval_sha256"],
        output_dir=Path(request["output_dir"]),
        python_executable=Path(sys.executable),
        _controller_nonce=request["nonce"],
        quality_experiment=request.get("quality_experiment", False),
        feature_store_reuse_path=(
            Path(request["feature_store_reuse_path"])
            if request.get("feature_store_reuse_path") else None),
        feature_store_reuse_sha256=request.get("feature_store_reuse_sha256"),
        quality_recovery_checkpoint_path=(
            Path(request["quality_recovery_checkpoint_path"])
            if request.get("quality_recovery_checkpoint_path") else None),
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--child":
        raise SystemExit("Use execute_supervised_paysim with owner approval")
    _child(Path(sys.argv[2]))
