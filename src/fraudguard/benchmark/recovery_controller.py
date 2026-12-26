"""Whole-pipeline resource and power guard for owner-approved PaySim recovery."""

import json
import os
import secrets
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from fraudguard.benchmark.disk_temporal import load_candidate_window_profile
from fraudguard.benchmark.execution_runtime import WorkerLimits, run_bounded_worker
from fraudguard.benchmark.pipeline import BoostingRunConfig
from fraudguard.benchmark.recovery_consumption import (
    require_unconsumed,
    validate_consumption,
)
from fraudguard.benchmark.recovery_contract import (
    load_recovery_approval,
    validate_consolidated_folds,
    validate_recovery_checkpoint,
)
from fraudguard.benchmark.recovery_pipeline import execute_approved_recovery
from fraudguard.benchmark.windows_power import execution_scoped_awake
from fraudguard.datasets.manifest import DatasetManifest, sha256_file


def execute_supervised_paysim_recovery(source: Path, *, approval_path: Path,
                                       approval_sha256: str, checkpoint_path: Path,
                                       run_root: Path,
                                       python_executable: Path = Path(sys.executable)
                                       ) -> dict:
    """Run only the new six-fit recovery after exact approval and stale-lock checks."""
    root = Path(__file__).resolve().parents[3]
    private_root = root / "data/experiments"
    if (not run_root.resolve().is_relative_to(private_root.resolve())
        or run_root.exists() or not python_executable.is_file()):
        raise ValueError("Recovery needs a new private run directory and Python runtime")
    manifest = DatasetManifest.model_validate_json(
        (root / "configs/datasets/manifests/paysim-v2.json").read_text(encoding="utf-8")
    )
    windows = load_candidate_window_profile(root / "configs/benchmark/windows/paysim.v1.json")
    configs = {family: BoostingRunConfig.model_validate_json(
        (root / "configs/benchmark/training" / f"paysim_{family}.v1.json")
        .read_text(encoding="utf-8")) for family in ("xgboost", "lightgbm")}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=root, text=True).strip()
    approval = load_recovery_approval(
        approval_path, expected_sha256=approval_sha256, manifest=manifest,
        windows=windows, configs=configs, code_revision=revision,
        checkpoint_sha256=sha256_file(checkpoint_path),
    )
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all",
                                "--", "src", "configs"],
                               cwd=root, text=True).strip():
        raise PermissionError("Recovery requires a clean reviewed Git revision")
    validate_recovery_checkpoint(root, checkpoint_path, approval)
    require_unconsumed(root, approval_sha256)
    if (manifest.file_sha256.get(source.name) != approval.source_file_sha256
        or sha256_file(source) != approval.source_file_sha256):
        raise PermissionError("Recovery source identity changed")
    run_root.mkdir()
    incomplete = run_root / "INCOMPLETE_CONTROLLER"
    incomplete.write_text("PaySim recovery supervision incomplete.\n", encoding="utf-8")
    nonce = secrets.token_hex(32)
    request = run_root / "recovery-request.json"
    request.write_text(json.dumps({
        "source": str(source.resolve()), "approval_path": str(approval_path.resolve()),
        "approval_sha256": approval_sha256,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "output_dir": str(run_root / "research"), "nonce": nonce,
    }, sort_keys=True), encoding="utf-8")
    environment = dict(os.environ)
    environment["FRAUDGUARD_RESEARCH_CONTROLLER_NONCE"] = nonce
    environment["FRAUDGUARD_RESEARCH_CONTROLLER_PID"] = str(os.getpid())
    source_root = str(root / "src")
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
    limits = WorkerLimits(
        approval.max_total_seconds, approval.max_aggregate_rss_mb,
        approval.max_scratch_mb, approval.min_initial_available_ram_mb,
        approval.min_available_ram_mb, approval.max_supervision_gap_seconds,
    )
    try:
        with execution_scoped_awake():
            measured = run_bounded_worker(
                (str(python_executable), "-m", "fraudguard.benchmark.recovery_controller",
                 "--child", str(request)),
                scratch=run_root, limits=limits, environment=environment,
                log_path=run_root / "controller-worker.log",
                trace_path=run_root / "controller-resource-trace.jsonl",
                require_process_tree=True,
            )
        report_path = run_root / "research/research-report.json"
        if (not report_path.is_file()
            or (run_root / "research/INCOMPLETE_RUN").exists()):
            raise RuntimeError("PaySim recovery did not publish a complete report")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("dataset_id") != "paysim-v2"
            or report.get("holdout_evaluated") is not False
            or report.get("original_execution_id") != approval.original_execution_id
            or report.get("code_revision") != revision):
            raise RuntimeError("Recovery report identity or holdout policy changed")
        validate_consolidated_folds(
            report.get("folds", []), completed=approval.completed_pairs,
            remaining=approval.remaining_pairs,
        )
        validate_consumption(
            root, approval_sha256, approval,
            execution_id=report["execution_id"],
            output_dir=run_root / "research",
        )
        resources = {"measured": asdict(measured), "code_revision": revision,
                     "original_execution_id": approval.original_execution_id,
                     "approval_sha256": approval_sha256,
                     "checkpoint_manifest_sha256": approval.checkpoint_manifest_sha256}
        (run_root / "controller-result.json").write_text(
            json.dumps(resources, sort_keys=True, indent=2) + "\n", encoding="utf-8"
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
    execute_approved_recovery(
        Path(request["source"]), approval_path=Path(request["approval_path"]),
        approval_sha256=request["approval_sha256"],
        checkpoint_path=Path(request["checkpoint_path"]),
        output_dir=Path(request["output_dir"]),
        python_executable=Path(sys.executable), _controller_nonce=request["nonce"],
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--child":
        raise SystemExit("Use owner-approved supervised PaySim recovery entry point")
    _child(Path(sys.argv[2]))
