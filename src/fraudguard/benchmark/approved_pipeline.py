"""Owner-gated restricted benchmark execution; the final holdout stays sealed."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from fraudguard.benchmark.approval import load_execution_approval
from fraudguard.benchmark.cold_start import TrainingHistoryIndex
from fraudguard.benchmark.contracts import HEADERS, iter_adapt_rows
from fraudguard.benchmark.disk_temporal import (
    load_candidate_window_profile,
    plan_disk_temporal,
)
from fraudguard.benchmark.execution_runtime import WorkerLimits
from fraudguard.benchmark.indexed_store import ClassSupport, IndexedFeatureStore
from fraudguard.benchmark.matrix_store import materialize_partition
from fraudguard.benchmark.metrics import evaluate_cohorts, summarize_fold_stability
from fraudguard.benchmark.native_runner import run_native_fit
from fraudguard.benchmark.pipeline import BoostingRunConfig
from fraudguard.benchmark.preprocessing import PreprocessConfig, fit_for_rows_indexed
from fraudguard.benchmark.real_estimators import NativeFitRequest
from fraudguard.benchmark.research_supervision import ResearchRunSupervisor
from fraudguard.benchmark.scalable import ScalableFeatureConfig
from fraudguard.datasets.manifest import DatasetManifest, sha256_file

DATASET_NAMES = {"ulb-creditcard-v3": "ulb", "paysim-v2": "paysim",
                 "ibm-aml-hi-small-v8": "ibm_hi_small"}


def _controller_is_ancestor(controller_pid: int) -> bool:
    """Accept the supervised Windows venv launcher between controller and worker."""
    if controller_pid == os.getppid():
        return True
    try:
        import psutil
    except ImportError:
        return False
    try:
        return any(parent.pid == controller_pid
                   for parent in psutil.Process(os.getpid()).parents())
    except (psutil.Error, OSError, ValueError):
        return False


def _require_dataset_execution_policy(dataset_id: str,
                                      controller_nonce: str | None) -> None:
    """Keep ULB's approved path, require PaySim supervision, gate future IBM."""
    if dataset_id == "ulb-creditcard-v3":
        return
    if dataset_id == "ibm-aml-hi-small-v8":
        raise PermissionError("IBM AML needs a separately reviewed execution policy")
    if dataset_id != "paysim-v2":
        raise ValueError("Unapproved benchmark dataset")
    controller_pid = os.environ.get("FRAUDGUARD_RESEARCH_CONTROLLER_PID", "")
    if (type(controller_nonce) is not str or len(controller_nonce) != 64
        or os.environ.get("FRAUDGUARD_RESEARCH_CONTROLLER_NONCE") != controller_nonce
        or not controller_pid.isdecimal() or int(controller_pid) < 1
        or not _controller_is_ancestor(int(controller_pid))):
        raise PermissionError("PaySim research requires the aggregate controller")


def training_class_weight_ratio(fit_support: ClassSupport, policy: str) -> float:
    """Use negative/positive support from the fit partition only."""
    if (not isinstance(fit_support, ClassSupport)
        or not fit_support.has_both_classes
        or policy not in {"none", "training_ratio"}):
        raise ValueError("Invalid fit-only class weighting request")
    return (fit_support.negative / fit_support.positive
            if policy == "training_ratio" else 1.0)


def _source_rows(dataset_id: str, path: Path, source_sha: str):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = tuple(next(reader))
        if header != HEADERS[dataset_id]:
            raise ValueError("Unverified public benchmark source schema")
        yield from iter_adapt_rows(dataset_id, header,
                                   (tuple(row) for row in reader), source_sha)


def write_outer_predictions(path: Path, *, fold_number: int,
                            metadata: tuple, probabilities: tuple[float, ...],
                            expected_source_row_sha256: str) -> dict:
    """Bind private outer scores to stable source rows without publishing partial output."""
    if (type(fold_number) is not int or fold_number < 1
        or path.exists() or not metadata or len(metadata) != len(probabilities)
        or type(expected_source_row_sha256) is not str
        or len(expected_source_row_sha256) != 64
        or any(char not in "0123456789abcdef"
               for char in expected_source_row_sha256)):
        raise ValueError("Invalid outer-validation export request")
    pending = path.with_name(path.name + ".partial")
    if pending.exists():
        raise ValueError("Unresolved partial outer-validation export")
    try:
        row_digest = hashlib.sha256()
        with pending.open("w", encoding="utf-8", newline="\n") as output:
            for (source_row, _source_time, label, _grouping), score in zip(
                metadata, probabilities, strict=True
            ):
                if (type(source_row) is not int or source_row < 2
                    or type(label) is not int or label not in (0, 1)
                    or type(score) is not float or not math.isfinite(score)
                    or not 0 <= score <= 1):
                    raise ValueError("Invalid outer-validation row")
                row_digest.update(f"{source_row}\n".encode("ascii"))
                output.write(json.dumps({"source_row": source_row,
                                         "fold": fold_number, "label": label,
                                         "probability": score},
                                        sort_keys=True, separators=(",", ":")) + "\n")
        if row_digest.hexdigest() != expected_source_row_sha256:
            raise ValueError("Validation prediction/source row order mismatch")
        pending.replace(path)
        return {"file": path.name, "rows": len(metadata),
                "sha256": sha256_file(path),
                "source_row_sha256": row_digest.hexdigest()}
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def execute_approved_research(dataset_id: str, source: Path, *,
                              approval_path: Path, approval_sha256: str,
                              output_dir: Path, python_executable: Path = Path(sys.executable),
                              _controller_nonce: str | None = None,
                              ) -> dict:
    """Run at most one validated dataset; never score the final holdout."""
    if dataset_id not in DATASET_NAMES:
        raise ValueError("Unapproved benchmark dataset")
    root = Path(__file__).resolve().parents[3]
    name = DATASET_NAMES[dataset_id]
    manifest = DatasetManifest.model_validate_json(
        (root / "configs/datasets/manifests" / f"{dataset_id}.json")
        .read_text(encoding="utf-8"))
    windows = load_candidate_window_profile(
        root / "configs/benchmark/windows" / f"{name}.v1.json")
    code_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True,
    ).strip()
    approval = load_execution_approval(
        approval_path, expected_record_sha256=approval_sha256,
        manifest=manifest, code_revision=code_revision,
        split_config_id=windows.identity,
        source_file_sha256=windows.source_file_sha256,
        expected_source_rows=windows.expected_source_rows,
    )
    _require_dataset_execution_policy(dataset_id, _controller_nonce)
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=root, text=True,
    ).strip():
        raise PermissionError("Approved public execution requires a clean code revision")
    configs = {}
    for family in approval.allowed_models:
        config = BoostingRunConfig.model_validate_json(
            (root / "configs/benchmark/training" / f"{name}_{family}.v1.json")
            .read_text(encoding="utf-8"))
        if (config.identity != approval.model_config_ids[family]
            or config.dataset_id != dataset_id or config.model_family != family
            or config.device != "cpu" or config.max_workers > approval.max_workers
            or config.max_training_seconds > approval.max_training_seconds):
            raise PermissionError("Model plan or CPU execution is not approved")
        configs[family] = config
    if (manifest.file_sha256.get(source.name) != windows.source_file_sha256
        or not source.is_file()
        or sha256_file(source) != windows.source_file_sha256):
        raise ValueError("Approved source file fingerprint mismatch")
    if (not python_executable.is_file() or output_dir.exists()
        or shutil.disk_usage(output_dir.parent).free
        < approval.max_scratch_mb * 1024 * 1024):
        raise RuntimeError("Private output path or scratch budget unavailable")
    supervisor = ResearchRunSupervisor(
        root / "data/experiments/.locks", output_dir, dataset_id,
        windows.source_file_sha256,
    )
    supervisor.acquire()
    try:
        output_dir.mkdir(parents=True)
        (output_dir / "INCOMPLETE_RUN").write_text(
            "Execution in progress; no candidate may be promoted.\n",
            encoding="utf-8",
        )
        supervisor.start()
        with IndexedFeatureStore(output_dir / "features.sqlite3", dataset_id,
                                 windows.source_file_sha256) as store:
            receipt = store.ingest(
                _source_rows(dataset_id, source, windows.source_file_sha256),
                ScalableFeatureConfig(dataset_id, windows.source_file_sha256,
                                      source_is_ordered=dataset_id != "ibm-aml-hi-small-v8"),
                expected_source_rows=windows.expected_source_rows,
                temp_directory=output_dir,
            )
            plan = plan_disk_temporal(store, windows)
            report = {"status": "RESEARCH_CANDIDATE_ONLY", "dataset_id": dataset_id,
                      "execution_id": supervisor.execution_id,
                      "code_revision": code_revision,
                      "dataset_manifest_id": manifest.identity,
                      "source_file_sha256": receipt.source_file_sha256,
                      "ingestion_receipt": asdict(receipt),
                      "excluded_reasons": store.exclusion_counts(),
                      "temporal_plan": asdict(plan), "holdout_evaluated": False,
                      "folds": []}
            for fold in plan.folds:
                fold_dir = output_dir / f"fold-{fold.number}"
                fold_dir.mkdir()
                fitted = fit_for_rows_indexed(
                    store.iter_bucket_rows(*fold.fit_window), store,
                    PreprocessConfig(), temp_directory=output_dir,
                )
                (fold_dir / "preprocessing.json").write_text(
                    json.dumps({"schema": fitted.artifact_metadata(),
                                "columns": [asdict(column) for column in fitted.columns],
                                "fit_window": fold.fit_window}, sort_keys=True),
                    encoding="utf-8",
                )
                matrix_dir = fold_dir / "matrices"
                matrix_dir.mkdir()
                matrices = {}
                for role, window, support in (
                    ("train", fold.fit_window, fold.fit_support),
                    ("inner_stop", fold.inner_stop_window, fold.inner_stop_support),
                    ("outer_validation", fold.validation_window, fold.validation_support),
                ):
                    matrices[role] = materialize_partition(
                        store, fitted, store.iter_bucket_rows(*window),
                        row_count=support.total, label_for_row=store.label_for_row,
                        role=role, output_dir=matrix_dir,
                        max_matrix_mb=approval.max_scratch_mb,
                    )
                    if (matrices[role].positive != support.positive
                        or matrices[role].negative != support.negative):
                        raise RuntimeError("Frozen class support differs from model labels")
                fold_report = {"number": fold.number, "class_support": asdict(fold),
                               "feature_names": fitted.feature_names, "models": {}}
                for family, config in configs.items():
                    ratio = training_class_weight_ratio(
                        fold.fit_support, config.class_weight,
                    )
                    params = dict(config.hyperparameters)
                    rounds = int(params.pop("n_estimators", 100))
                    request = NativeFitRequest(
                        family, config.device, config.seed, config.max_workers,
                        rounds, config.early_stopping_rounds, ratio,
                        fitted.feature_names,
                        matrices["train"].x_path, matrices["train"].y_path,
                        matrices["inner_stop"].x_path, matrices["inner_stop"].y_path,
                        matrices["outer_validation"].x_path,
                        matrices["outer_validation"].y_path,
                        fold_dir / (f"{family}.json" if family == "xgboost" else
                                    f"{family}.txt"), fold_dir / f"{family}-result.json",
                        params,
                    )
                    result = run_native_fit(
                        request, scratch=output_dir,
                        limits=WorkerLimits(config.max_training_seconds,
                                            approval.max_rss_mb,
                                            approval.max_scratch_mb),
                        python_executable=python_executable, approval=approval,
                    )
                    for role, matrix in matrices.items():
                        if result.report.get("class_support", {}).get(role) != {
                            "positive": matrix.positive, "negative": matrix.negative,
                        }:
                            raise RuntimeError("Native label support differs from matrix manifest")
                    history = TrainingHistoryIndex.from_indexed_metadata(
                        dataset_id, receipt.source_file_sha256,
                        store.iter_bucket_metadata(fold.fit_window[0],
                                                   fold.inner_stop_window[1]),
                    )
                    metadata = tuple(store.iter_bucket_metadata(*fold.validation_window))
                    probabilities = tuple(result.report["validation_probabilities"])
                    if (len(metadata) != len(probabilities)
                        or len(metadata) != fold.validation_support.total
                        or fold.validation_window[1] >= plan.holdout_window[0]):
                        raise RuntimeError("Validation prediction/source identity mismatch")
                    cohorts = tuple(history.classify_identity(time_bin, grouping).cohorts
                                    for _, time_bin, _, grouping in metadata)
                    cohort_metrics = evaluate_cohorts(
                        tuple(label for _, _, label, _ in metadata), probabilities, cohorts,
                    )
                    prediction_manifest = write_outer_predictions(
                        fold_dir / f"{family}-outer-validation.jsonl",
                        fold_number=fold.number, metadata=metadata,
                        probabilities=probabilities,
                        expected_source_row_sha256=(
                            matrices["outer_validation"].source_row_sha256),
                    )
                    fold_report["models"][family] = {
                        "validation_metrics": result.report["validation_metrics"],
                        "cohort_metrics": cohort_metrics,
                        "model_sha256": sha256_file(request.model_path),
                        "outer_predictions": prediction_manifest,
                        "preprocessing_sha256": sha256_file(
                            fold_dir / "preprocessing.json"),
                        "model_bytes": result.report["model_bytes"],
                        "best_iteration": result.report["best_iteration"],
                        "hyperparameters": params,
                        "class_weight_ratio": ratio,
                        "resources": asdict(result.resources),
                    }
                report["folds"].append(fold_report)
                shutil.rmtree(matrix_dir)
            report["model_stability"] = {
                family: summarize_fold_stability(tuple(
                    fold["models"][family]["validation_metrics"]
                    for fold in report["folds"]
                )) for family in configs
            }
    except BaseException as error:
        if output_dir.is_dir():
            (output_dir / "INCOMPLETE_RUN").write_text(
                "Run failed; no candidate may be promoted. Inspect private logs.\n",
                encoding="utf-8",
            )
        supervisor.finish(error)
        raise
    else:
        try:
            supervisor.finish()
            (output_dir / "research-report.json").write_text(
                json.dumps(report, sort_keys=True, indent=2, default=str), encoding="utf-8",
            )
            (output_dir / "INCOMPLETE_RUN").unlink()
        except BaseException:
            (output_dir / "INCOMPLETE_RUN").write_text(
                "Final publication failed; no candidate may be promoted.\n",
                encoding="utf-8",
            )
            raise
        return report
