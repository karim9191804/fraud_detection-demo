"""Private six-fit PaySim recovery while retaining the original incomplete run."""

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from fraudguard.benchmark.approved_pipeline import (
    _require_dataset_execution_policy,
    _source_rows,
    training_class_weight_ratio,
    write_outer_predictions,
)
from fraudguard.benchmark.cold_start import TrainingHistoryIndex
from fraudguard.benchmark.disk_temporal import load_candidate_window_profile, plan_disk_temporal
from fraudguard.benchmark.execution_runtime import WorkerLimits
from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.matrix_store import materialize_partition
from fraudguard.benchmark.metrics import (
    evaluate_binary,
    evaluate_cohorts,
    summarize_fold_stability,
)
from fraudguard.benchmark.native_runner import run_native_fit
from fraudguard.benchmark.pipeline import BoostingRunConfig
from fraudguard.benchmark.preprocessing import PreprocessConfig, fit_for_rows_indexed
from fraudguard.benchmark.real_estimators import (
    NativeFitRequest,
    native_parameters,
    predict_saved_native,
)
from fraudguard.benchmark.recovery_consumption import (
    consume_before_first_fit,
    require_unconsumed,
    validate_consumption,
)
from fraudguard.benchmark.recovery_contract import (
    COMPLETED_PAIRS,
    RecoveryCheckpoint,
    load_recovery_approval,
    recovery_pair_action,
    validate_consolidated_folds,
    validate_recovery_checkpoint,
)
from fraudguard.benchmark.research_supervision import ResearchRunSupervisor
from fraudguard.benchmark.scalable import ScalableFeatureConfig
from fraudguard.datasets.manifest import DatasetManifest, sha256_file


def _validate_rebuilt_plan(receipt, plan, windows, checkpoint: RecoveryCheckpoint) -> None:
    if (receipt.record_fingerprint != checkpoint.record_fingerprint
        or receipt.exclusion_fingerprint != checkpoint.exclusion_fingerprint
        or plan.identity != checkpoint.temporal_plan_identity
        or plan.holdout_window != windows.holdout_window
        or not plan.holdout_sealed or len(plan.folds) != 5
        or any(fold.validation_window[1] >= plan.holdout_window[0]
               for fold in plan.folds)):
        raise PermissionError("Rebuilt source, fold scope or holdout boundary changed")


def _model_request(family: str, config: BoostingRunConfig, ratio: float,
                   names: tuple[str, ...], matrices: dict, fold_dir: Path) -> NativeFitRequest:
    params = dict(config.hyperparameters)
    rounds = int(params.pop("n_estimators", 100))
    return NativeFitRequest(
        family, config.device, config.seed, config.max_workers,
        rounds, config.early_stopping_rounds, ratio, names,
        matrices["train"].x_path, matrices["train"].y_path,
        matrices["inner_stop"].x_path, matrices["inner_stop"].y_path,
        matrices["outer_validation"].x_path, matrices["outer_validation"].y_path,
        fold_dir / (f"{family}.json" if family == "xgboost" else f"{family}.txt"),
        fold_dir / f"{family}-result.json", params,
    )


def _verified_original_result(checkpoint: RecoveryCheckpoint, old_fold: Path,
                              family: str, fold, fitted, ratio: float,
                              config: BoostingRunConfig, matrix) -> dict:
    """Reload every outer probability; reject changed labels or model semantics."""
    import numpy as np

    result = json.loads((old_fold / f"{family}-result.json").read_text(encoding="utf-8"))
    suffix = ".json" if family == "xgboost" else ".txt"
    model_name = f"{family}{suffix}"
    model_key = f"fold-{fold.number}/{model_name}"
    model_path = old_fold / model_name
    if (result.get("family") != family or result.get("device_used") != "cpu"
        or tuple(result.get("feature_names", ())) != fitted.feature_names
        or result.get("class_weight_ratio") != ratio
        or result.get("model_bytes") != checkpoint.files[model_key].bytes
        or result.get("reload_max_abs_error") != 0.0
        or result.get("class_support", {}).get("outer_validation") != {
            "positive": matrix.positive, "negative": matrix.negative,
        }
        or result.get("class_support", {}).get("train") != {
            "positive": fold.fit_support.positive,
            "negative": fold.fit_support.negative,
        }
        or result.get("class_support", {}).get("inner_stop") != {
            "positive": fold.inner_stop_support.positive,
            "negative": fold.inner_stop_support.negative,
        }):
        raise ValueError("Recovered native result differs from frozen fold")
    params = dict(config.hyperparameters)
    rounds = int(params.pop("n_estimators", 100))
    request = NativeFitRequest(
        family, config.device, config.seed, config.max_workers,
        rounds, config.early_stopping_rounds, ratio, fitted.feature_names,
        matrix.x_path, matrix.y_path, matrix.x_path, matrix.y_path,
        matrix.x_path, matrix.y_path, model_path, old_fold / f"{family}-result.json",
        params,
    )
    if (result.get("hyperparameters") != params
        or result.get("native_parameters") != native_parameters(request)
        or not 1 <= result.get("best_iteration", 0) <= rounds):
        raise ValueError("Recovered estimator parameters changed")
    values = np.load(matrix.x_path, mmap_mode="r", allow_pickle=False)
    reloaded = predict_saved_native(
        family, model_path, values, tree_count=result["best_iteration"],
        feature_names=fitted.feature_names,
        expected_sha256=checkpoint.files[model_key].sha256,
    )
    saved = np.asarray(result["validation_probabilities"], dtype="float64")
    if (saved.shape != reloaded.shape
        or float(np.max(np.abs(saved - reloaded))) > 1e-12):
        raise ValueError("Recovered saved-model prediction parity failed")
    labels = np.load(matrix.y_path, mmap_mode="r", allow_pickle=False)
    recalculated = evaluate_binary(
        tuple(int(value) for value in labels), tuple(float(value) for value in saved),
    )
    if json.loads(json.dumps(recalculated)) != result["validation_metrics"]:
        raise ValueError("Recovered validation metrics differ from source labels")
    return result


def _completed_pair_report(checkpoint: RecoveryCheckpoint, old_fold: Path,
                           fold_dir: Path, family: str, fold, fitted, config,
                           matrix, metadata, cohorts) -> dict:
    ratio = training_class_weight_ratio(fold.fit_support, config.class_weight)
    result = _verified_original_result(checkpoint, old_fold, family, fold,
                                       fitted, ratio, config, matrix)
    probabilities = tuple(result["validation_probabilities"])
    original_export = checkpoint.files[
        f"fold-{fold.number}/{family}-outer-validation.jsonl"
    ]
    prediction_manifest = write_outer_predictions(
        fold_dir / f"{family}-outer-validation.jsonl",
        fold_number=fold.number, metadata=metadata, probabilities=probabilities,
        expected_source_row_sha256=matrix.source_row_sha256,
    )
    if (prediction_manifest["sha256"] != original_export.sha256
        or prediction_manifest["rows"] != fold.validation_support.total):
        raise ValueError("Recovered prediction export differs from original")
    cohort_metrics = evaluate_cohorts(
        tuple(label for _, _, label, _ in metadata), probabilities, cohorts,
    )
    suffix = ".json" if family == "xgboost" else ".txt"
    return {
        "provenance": "ORIGINAL_VERIFIED",
        "original_execution_id": checkpoint.original_execution_id,
        "original_code_revision": checkpoint.original_code_revision,
        "original_model_relative_path": (
            f"fold-{fold.number}/{family}{suffix}"
        ),
        "original_model_sha256": checkpoint.files[
            f"fold-{fold.number}/{family}{suffix}"
        ].sha256,
        "validation_metrics": result["validation_metrics"],
        "cohort_metrics": cohort_metrics,
        "outer_predictions": prediction_manifest,
        "preprocessing_sha256": checkpoint.files[
            f"fold-{fold.number}/preprocessing.json"
        ].sha256,
        "best_iteration": result["best_iteration"],
        "hyperparameters": result["hyperparameters"],
        "class_weight_ratio": ratio,
        "resources": {"status": "ORIGINAL_FIT_RESOURCE_RESULT_NOT_PERSISTED"},
    }


def execute_approved_recovery(source: Path, *, approval_path: Path,
                              approval_sha256: str, checkpoint_path: Path,
                              output_dir: Path,
                              python_executable: Path = Path(sys.executable),
                              _controller_nonce: str | None = None) -> dict:
    """Rebuild source and run only the six remaining approved native pairs."""
    root = Path(__file__).resolve().parents[3]
    return _execute_recovery(
        root, source, approval_path=approval_path,
        approval_sha256=approval_sha256, checkpoint_path=checkpoint_path,
        output_dir=output_dir, python_executable=python_executable,
        _controller_nonce=_controller_nonce,
    )


def _execute_recovery(root: Path, source: Path, *, approval_path: Path,
                      approval_sha256: str, checkpoint_path: Path,
                      output_dir: Path, python_executable: Path,
                      _controller_nonce: str | None) -> dict:
    """Internal executor with a fixed root supplied by the public entry point."""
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
    _require_dataset_execution_policy("paysim-v2", _controller_nonce)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all",
                                "--", "src", "configs"],
                               cwd=root, text=True).strip():
        raise PermissionError("Recovery requires a clean reviewed code revision")
    checkpoint = validate_recovery_checkpoint(root, checkpoint_path, approval)
    require_unconsumed(root, approval_sha256)
    if (manifest.file_sha256.get(source.name) != approval.source_file_sha256
        or sha256_file(source) != approval.source_file_sha256
        or not python_executable.is_file() or output_dir.exists()
        or not output_dir.resolve().is_relative_to(
            (root / "data/experiments").resolve()
        ) or shutil.disk_usage(output_dir.parent).free
            < approval.max_scratch_mb * 1024 * 1024):
        raise PermissionError("Approved recovery source, runtime or scratch invalid")
    original = root / "data/experiments" / checkpoint.original_run_id / "research"
    supervisor = ResearchRunSupervisor(root / "data/experiments/.locks", output_dir,
                                       "paysim-v2-recovery", approval.source_file_sha256)
    supervisor.acquire()
    try:
        output_dir.mkdir()
        (output_dir / "INCOMPLETE_RUN").write_text(
            "Recovery in progress; no candidate may be promoted.\n", encoding="utf-8"
        )
        supervisor.start()
        with IndexedFeatureStore(output_dir / "features.sqlite3", "paysim-v2",
                                 approval.source_file_sha256) as store:
            receipt = store.ingest(
                _source_rows("paysim-v2", source, approval.source_file_sha256),
                ScalableFeatureConfig("paysim-v2", approval.source_file_sha256,
                                      source_is_ordered=True),
                expected_source_rows=approval.expected_source_rows,
                temp_directory=output_dir,
            )
            plan = plan_disk_temporal(store, windows)
            _validate_rebuilt_plan(receipt, plan, windows, checkpoint)
            report = {
                "status": "RESEARCH_CANDIDATE_ONLY", "dataset_id": "paysim-v2",
                "execution_id": supervisor.execution_id,
                "code_revision": revision,
                "original_execution_id": checkpoint.original_execution_id,
                "original_run_id": checkpoint.original_run_id,
                "original_code_revision": checkpoint.original_code_revision,
                "original_approval_sha256": checkpoint.original_approval_sha256,
                "checkpoint_manifest_sha256": approval.checkpoint_manifest_sha256,
                "recovery_pair_scope": {
                    "completed": [pair.model_dump() for pair in approval.completed_pairs],
                    "new_fits": [pair.model_dump() for pair in approval.remaining_pairs],
                },
                "dataset_manifest_id": manifest.identity,
                "source_file_sha256": receipt.source_file_sha256,
                "ingestion_receipt": asdict(receipt),
                "excluded_reasons": store.exclusion_counts(),
                "temporal_plan": asdict(plan), "holdout_evaluated": False,
                "folds": [],
            }
            consumed = False
            for fold in plan.folds:
                fold_dir = output_dir / f"fold-{fold.number}"
                fold_dir.mkdir()
                fitted = fit_for_rows_indexed(
                    store.iter_bucket_rows(*fold.fit_window), store,
                    PreprocessConfig(), temp_directory=output_dir,
                )
                preprocessing = json.dumps({
                    "schema": fitted.artifact_metadata(),
                    "columns": [asdict(column) for column in fitted.columns],
                    "fit_window": fold.fit_window,
                }, sort_keys=True)
                if fold.number <= 2:
                    expected = checkpoint.files[f"fold-{fold.number}/preprocessing.json"]
                    if (len(preprocessing.encode("utf-8")) != expected.bytes
                        or sha256_file(original / f"fold-{fold.number}/preprocessing.json")
                            != expected.sha256
                        or preprocessing != (original / f"fold-{fold.number}/preprocessing.json")
                            .read_text(encoding="utf-8")):
                        raise ValueError("Rebuilt preprocessing differs from completed fit")
                (fold_dir / "preprocessing.json").write_text(preprocessing, encoding="utf-8")
                matrix_dir = fold_dir / "matrices"
                matrix_dir.mkdir()
                roles = (("outer_validation", fold.validation_window,
                          fold.validation_support),) if fold.number <= 2 else (
                    ("train", fold.fit_window, fold.fit_support),
                    ("inner_stop", fold.inner_stop_window, fold.inner_stop_support),
                    ("outer_validation", fold.validation_window, fold.validation_support),
                )
                matrices = {}
                for role, window, support in roles:
                    matrix = materialize_partition(
                        store, fitted, store.iter_bucket_rows(*window),
                        row_count=support.total, label_for_row=store.label_for_row,
                        role=role, output_dir=matrix_dir,
                        max_matrix_mb=approval.max_scratch_mb,
                    )
                    if (matrix.positive != support.positive
                        or matrix.negative != support.negative):
                        raise RuntimeError("Rebuilt matrix class support changed")
                    matrices[role] = matrix
                history = TrainingHistoryIndex.from_indexed_metadata(
                    "paysim-v2", receipt.source_file_sha256,
                    store.iter_bucket_metadata(fold.fit_window[0],
                                               fold.inner_stop_window[1]),
                )
                metadata = tuple(store.iter_bucket_metadata(*fold.validation_window))
                if (len(metadata) != fold.validation_support.total
                    or fold.validation_window[1] >= plan.holdout_window[0]):
                    raise RuntimeError("Recovery validation metadata or holdout boundary changed")
                cohorts = tuple(history.classify_identity(time_bin, grouping).cohorts
                                for _, time_bin, _, grouping in metadata)
                fold_report = {"number": fold.number, "class_support": asdict(fold),
                               "feature_names": fitted.feature_names, "models": {}}
                for family, config in configs.items():
                    if recovery_pair_action(fold.number, family, approval) == "REUSE":
                        fold_report["models"][family] = _completed_pair_report(
                            checkpoint, original / f"fold-{fold.number}", fold_dir,
                            family, fold, fitted, config,
                            matrices["outer_validation"], metadata, cohorts,
                        )
                        continue
                    ratio = training_class_weight_ratio(
                        fold.fit_support, config.class_weight,
                    )
                    request = _model_request(family, config, ratio,
                                             fitted.feature_names, matrices, fold_dir)
                    if not consumed:
                        receipt_path = consume_before_first_fit(
                            root, approval_sha256, approval,
                            execution_id=supervisor.execution_id,
                            output_dir=output_dir,
                        )
                        report["authorization_consumption"] = {
                            "receipt_relative_path": str(receipt_path.relative_to(root)),
                            "receipt_sha256": sha256_file(receipt_path),
                        }
                        consumed = True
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
                            raise RuntimeError("New native label support changed")
                    probabilities = tuple(result.report["validation_probabilities"])
                    prediction_manifest = write_outer_predictions(
                        fold_dir / f"{family}-outer-validation.jsonl",
                        fold_number=fold.number, metadata=metadata,
                        probabilities=probabilities,
                        expected_source_row_sha256=(
                            matrices["outer_validation"].source_row_sha256),
                    )
                    cohort_metrics = evaluate_cohorts(
                        tuple(label for _, _, label, _ in metadata),
                        probabilities, cohorts,
                    )
                    fold_report["models"][family] = {
                        "provenance": "RECOVERY_NEW_FIT",
                        "code_revision": revision,
                        "validation_metrics": result.report["validation_metrics"],
                        "cohort_metrics": cohort_metrics,
                        "model_sha256": sha256_file(request.model_path),
                        "outer_predictions": prediction_manifest,
                        "preprocessing_sha256": sha256_file(
                            fold_dir / "preprocessing.json"),
                        "model_bytes": result.report["model_bytes"],
                        "best_iteration": result.report["best_iteration"],
                        "hyperparameters": request.hyperparameters,
                        "class_weight_ratio": ratio,
                        "resources": asdict(result.resources),
                    }
                report["folds"].append(fold_report)
                if not matrix_dir.resolve().is_relative_to(output_dir.resolve()):
                    raise RuntimeError("Recovery matrix cleanup escaped private run")
                shutil.rmtree(matrix_dir)
            validate_consolidated_folds(
                report["folds"], completed=COMPLETED_PAIRS,
                remaining=approval.remaining_pairs,
            )
            receipt_path = validate_consumption(
                root, approval_sha256, approval,
                execution_id=supervisor.execution_id, output_dir=output_dir,
            )
            if report["authorization_consumption"]["receipt_sha256"] != sha256_file(
                receipt_path
            ):
                raise PermissionError("Recovery authorization receipt changed")
            validate_recovery_checkpoint(root, checkpoint_path, approval)
            report["model_stability"] = {
                family: summarize_fold_stability(tuple(
                    fold["models"][family]["validation_metrics"]
                    for fold in report["folds"]
                )) for family in configs
            }
    except BaseException as error:
        if output_dir.is_dir():
            (output_dir / "INCOMPLETE_RUN").write_text(
                "Recovery failed; no candidate may be promoted.\n", encoding="utf-8"
            )
        supervisor.finish(error)
        raise
    else:
        try:
            supervisor.finish()
            (output_dir / "research-report.json").write_text(
                json.dumps(report, sort_keys=True, indent=2, default=str),
                encoding="utf-8",
            )
            (output_dir / "INCOMPLETE_RUN").unlink()
        except BaseException:
            (output_dir / "INCOMPLETE_RUN").write_text(
                "Recovery publication failed; no candidate may be promoted.\n",
                encoding="utf-8",
            )
            raise
        return report
