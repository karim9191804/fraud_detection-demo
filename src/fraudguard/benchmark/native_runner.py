"""Supervised research-only entry point for optional native estimators."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fraudguard.benchmark.execution_runtime import (
    WorkerLimits,
    WorkerResult,
    run_bounded_worker,
)
from fraudguard.benchmark.real_estimators import NativeFitRequest

if TYPE_CHECKING:
    from fraudguard.benchmark.approval import ExecutionApproval


@dataclass(frozen=True)
class NativeRunResult:
    report: dict
    resources: WorkerResult


def run_native_fit(request: NativeFitRequest, *, scratch: Path, limits: WorkerLimits,
                   python_executable: Path = Path(sys.executable),
                   synthetic_fixture: bool = False,
                   approval: ExecutionApproval | None = None) -> NativeRunResult:
    """Run a bounded child process; public-source use requires a separate approval gate."""
    if not scratch.is_dir() or not python_executable.is_file():
        raise ValueError("Missing private scratch directory or Python runtime")
    if not synthetic_fixture:
        if (approval is None or request.family not in approval.allowed_models
            or limits.max_seconds > approval.max_training_seconds
            or limits.max_rss_mb > approval.max_rss_mb
            or limits.max_scratch_mb > approval.max_scratch_mb
            or request.workers > approval.max_workers
            or (approval.feature_experiment_id == "baseline-v1"
                and request.early_stop_metric != "logloss")):
            raise PermissionError("Public benchmark fitting requires matching owner approval")
    if (not request.model_path.resolve().is_relative_to(scratch.resolve())
        or not request.result_path.resolve().is_relative_to(scratch.resolve())):
        raise ValueError("Native artifacts must stay in approved private scratch")
    request_file = request.result_path.with_name("native-fit-request.json")
    if request_file.exists():
        raise ValueError("A fresh native worker request path is required")
    payload = asdict(request)
    for key in ("train_x", "train_y", "early_x", "early_y", "validation_x",
                "validation_y", "model_path", "result_path"):
        payload[key] = str(payload[key])
    request_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    environment = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2])
    existing_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = source_root + (os.pathsep + existing_path
                                                 if existing_path else "")
    try:
        resources = run_bounded_worker(
            (str(python_executable), "-m", "fraudguard.benchmark.real_estimators",
             str(request_file)),
            scratch=scratch, limits=limits, environment=environment,
            log_path=request.result_path.with_name("native-worker.log"),
            require_process_tree=True,
        )
        if not request.result_path.is_file() or not request.model_path.is_file():
            raise RuntimeError("Native worker did not publish complete private artifacts")
        report = json.loads(request.result_path.read_text(encoding="utf-8"))
        if (report.get("family") != request.family
            or tuple(report.get("feature_names", ())) != request.feature_names
            or report.get("class_order") != [0, 1]
            or report.get("class_weight_ratio") != request.class_weight_ratio
            or report.get("early_stop_metric") != request.early_stop_metric
            or report.get("native_parameters", {}).get("scale_pos_weight")
            != request.class_weight_ratio):
            raise RuntimeError("Native artifact schema mismatch")
        return NativeRunResult(report, resources)
    except BaseException:
        request.result_path.unlink(missing_ok=True)
        request.model_path.unlink(missing_ok=True)
        raise
    finally:
        request_file.unlink(missing_ok=True)
