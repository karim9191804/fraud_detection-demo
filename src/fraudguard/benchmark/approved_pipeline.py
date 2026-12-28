"""Owner-gated restricted benchmark execution; the final holdout stays sealed."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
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
from fraudguard.benchmark.feature_store_reuse import open_verified_paysim_store
from fraudguard.benchmark.indexed_store import ClassSupport, IndexedFeatureStore
from fraudguard.benchmark.matrix_store import materialize_partition
from fraudguard.benchmark.metrics import evaluate_cohorts, summarize_fold_stability
from fraudguard.benchmark.native_runner import run_native_fit
from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID, FAMILIES
from fraudguard.benchmark.pipeline import BoostingRunConfig
from fraudguard.benchmark.preprocessing import PreprocessConfig, fit_for_rows_indexed
from fraudguard.benchmark.quality_checkpoint import (
    JOURNAL_NAME,
    initialize_quality_journal,
    load_quality_checkpoint,
    record_quality_pair,
)
from fraudguard.benchmark.quality_consumption import (
    consume_quality_authorization,
    require_quality_unconsumed,
    validate_quality_consumption,
)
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


def _run_fold_feature_family(store, fold, *, dataset_id: str, receipt,
                             folder: Path, selected_features: tuple[str, ...],
                             configs: dict, approval, output_dir: Path,
                             python_executable: Path, early_stop_metric: str,
                             holdout_start, synthetic_fixture: bool = False,
                             before_first_fit: Callable[[], None] | None = None,
                             feature_family_name: str | None = None,
                             reused_pairs: dict | None = None,
                             reused_root: Path | None = None,
                             on_pair_completed: Callable | None = None) -> dict:
    """Fit both approved estimators on one identical, fold-local feature family."""
    folder.mkdir(parents=True)
    fitted = fit_for_rows_indexed(
        store.iter_bucket_rows(*fold.fit_window), store,
        PreprocessConfig(selected_features=selected_features),
        temp_directory=output_dir,
    )
    preprocessing_path = folder / "preprocessing.json"
    preprocessing_metadata = {"schema": fitted.artifact_metadata(),
                              "columns": [asdict(column) for column in fitted.columns],
                              "fit_window": fold.fit_window}
    if selected_features:
        preprocessing_metadata.update({"feature_set_id": receipt.feature_set_id,
                                       "selected_features": selected_features})
    preprocessing_path.write_text(json.dumps(preprocessing_metadata, sort_keys=True),
                                  encoding="utf-8")
    matrix_dir = folder / "matrices"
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
    model_reports = {}
    for model_family, config in configs.items():
        ratio = training_class_weight_ratio(fold.fit_support, config.class_weight)
        params = dict(config.hyperparameters)
        rounds = int(params.pop("n_estimators", 100))
        request = NativeFitRequest(
            model_family, config.device, config.seed, config.max_workers,
            rounds, config.early_stopping_rounds, ratio, fitted.feature_names,
            matrices["train"].x_path, matrices["train"].y_path,
            matrices["inner_stop"].x_path, matrices["inner_stop"].y_path,
            matrices["outer_validation"].x_path,
            matrices["outer_validation"].y_path,
            folder / (f"{model_family}.json" if model_family == "xgboost"
                      else f"{model_family}.txt"),
            folder / f"{model_family}-result.json", params,
            early_stop_metric=early_stop_metric,
        )
        pair_key = f"{fold.number}:{feature_family_name}:{model_family}"
        reused = (reused_pairs or {}).get(pair_key)
        artifacts = (preprocessing_path, request.model_path, request.result_path,
                     folder / f"{model_family}-outer-validation.jsonl")
        if reused is not None:
            if (reused_root is None or feature_family_name is None
                or sha256_file(preprocessing_path) != reused["report"].get(
                    "preprocessing_sha256")
                or tuple(reused["report"].get("feature_names", ()))
                   != fitted.feature_names
                or tuple(reused["report"].get("selected_features", ()))
                   != selected_features
                or reused["report"].get("model_config_id") != config.identity
                or reused["report"].get("class_weight_ratio") != ratio
                or reused["report"].get("early_stop_metric") != early_stop_metric):
                raise PermissionError("Recovered quality pair differs from frozen plan")
            for artifact in artifacts[1:]:
                original = reused_root / artifact.relative_to(output_dir)
                shutil.copyfile(original, artifact)
                fingerprint = reused["files"][artifact.relative_to(
                    output_dir).as_posix()]
                if (artifact.stat().st_size != fingerprint["bytes"]
                    or sha256_file(artifact) != fingerprint["sha256"]):
                    raise PermissionError("Recovered quality artifact copy changed")
            restored = {**reused["report"], "provenance": "RECOVERY_VERIFIED_REUSE"}
            if on_pair_completed is not None:
                on_pair_completed((fold.number, feature_family_name, model_family),
                                  restored, artifacts)
            model_reports[model_family] = restored
            continue
        if before_first_fit is not None:
            before_first_fit()
        result = run_native_fit(
            request, scratch=output_dir,
            limits=WorkerLimits(config.max_training_seconds,
                                approval.max_rss_mb, approval.max_scratch_mb),
            python_executable=python_executable,
            approval=None if synthetic_fixture else approval,
            synthetic_fixture=synthetic_fixture,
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
            or fold.validation_window[1] >= holdout_start):
            raise RuntimeError("Validation prediction/source identity mismatch")
        cohorts = tuple(history.classify_identity(time_bin, grouping).cohorts
                        for _, time_bin, _, grouping in metadata)
        cohort_metrics = evaluate_cohorts(
            tuple(label for _, _, label, _ in metadata), probabilities, cohorts,
        )
        prediction_manifest = write_outer_predictions(
            folder / f"{model_family}-outer-validation.jsonl",
            fold_number=fold.number, metadata=metadata,
            probabilities=probabilities,
            expected_source_row_sha256=(
                matrices["outer_validation"].source_row_sha256),
        )
        model_reports[model_family] = {
            "feature_names": fitted.feature_names,
            "selected_features": selected_features,
            "validation_metrics": result.report["validation_metrics"],
            "cohort_metrics": cohort_metrics,
            "model_sha256": sha256_file(request.model_path),
            "outer_predictions": prediction_manifest,
            "preprocessing_sha256": sha256_file(preprocessing_path),
            "model_bytes": result.report["model_bytes"],
            "best_iteration": result.report["best_iteration"],
            "hyperparameters": params,
            "model_config_id": config.identity,
            "seed": config.seed,
            "native_parameters": result.report["native_parameters"],
            "native_library_version": result.report["library_version"],
            "native_result_sha256": sha256_file(request.result_path),
            "class_weight_ratio": ratio,
            "early_stop_metric": early_stop_metric,
            "early_stopping_rounds": config.early_stopping_rounds,
            "resources": asdict(result.resources),
            "provenance": "NEW_FIT",
        }
        if on_pair_completed is not None:
            on_pair_completed((fold.number, feature_family_name, model_family),
                              model_reports[model_family], artifacts)
    shutil.rmtree(matrix_dir)
    return {"feature_names": fitted.feature_names,
            "selected_features": selected_features, "models": model_reports}


def execute_approved_research(dataset_id: str, source: Path, *,
                              approval_path: Path, approval_sha256: str,
                              output_dir: Path, python_executable: Path = Path(sys.executable),
                              _controller_nonce: str | None = None,
                              quality_experiment: bool = False,
                              quality_recovery_checkpoint_path: Path | None = None,
                              feature_store_reuse_path: Path | None = None,
                              feature_store_reuse_sha256: str | None = None,
                              ) -> dict:
    """Run at most one validated dataset; never score the final holdout."""
    if dataset_id not in DATASET_NAMES:
        raise ValueError("Unapproved benchmark dataset")
    if type(quality_experiment) is not bool or (
        quality_experiment and dataset_id != "paysim-v2"
    ) or (
        quality_recovery_checkpoint_path is not None and not quality_experiment
    ) or (
        (feature_store_reuse_path is None) != (feature_store_reuse_sha256 is None)
        or feature_store_reuse_path is not None and not quality_experiment
    ):
        raise ValueError("PaySim quality experiment requires PaySim source")
    experiment_id = EXPERIMENT_ID if quality_experiment else "baseline-v1"
    recovery_sha = (sha256_file(quality_recovery_checkpoint_path)
                    if quality_recovery_checkpoint_path is not None else None)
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
        feature_experiment_id=experiment_id,
        feature_store_reuse_sha256=feature_store_reuse_sha256,
        quality_recovery_checkpoint_sha256=recovery_sha,
    )
    _require_dataset_execution_policy(dataset_id, _controller_nonce)
    checkpoint = None
    if quality_experiment:
        require_quality_unconsumed(root, approval_sha256)
        if quality_recovery_checkpoint_path is not None:
            checkpoint = load_quality_checkpoint(
                quality_recovery_checkpoint_path, expected_sha256=recovery_sha,
                private_root=root / "data/experiments",
                source_sha256=windows.source_file_sha256,
                code_revision=code_revision,
            )
            if approval.quality_original_approval_sha256 != checkpoint["approval_sha256"]:
                raise PermissionError("Original quality approval is not bound to recovery")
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
    quality_claimed = False

    def claim_quality_once() -> None:
        nonlocal quality_claimed
        if not quality_claimed:
            consume_quality_authorization(
                root, approval_sha256, approval,
                execution_id=supervisor.execution_id, output_dir=output_dir,
            )
            quality_claimed = True

    try:
        output_dir.mkdir(parents=True)
        (output_dir / "INCOMPLETE_RUN").write_text(
            "Execution in progress; no candidate may be promoted.\n",
            encoding="utf-8",
        )
        supervisor.start()
        store_context = (open_verified_paysim_store(
            feature_store_reuse_path, expected_sha256=feature_store_reuse_sha256,
            root=root, source_sha256=windows.source_file_sha256,
            temporal_config_id=windows.identity,
        ) if feature_store_reuse_path is not None else IndexedFeatureStore(
            output_dir / "features.sqlite3", dataset_id, windows.source_file_sha256))
        with store_context as store:
            receipt = (store.receipt if feature_store_reuse_path is not None else
                       store.ingest(
                           _source_rows(dataset_id, source, windows.source_file_sha256),
                           ScalableFeatureConfig(
                               dataset_id, windows.source_file_sha256,
                               source_is_ordered=dataset_id != "ibm-aml-hi-small-v8",
                               feature_set_id=("paysim-quality-v2" if quality_experiment
                                               else "baseline-v1")),
                           expected_source_rows=windows.expected_source_rows,
                           temp_directory=output_dir,
                       ))
            plan = plan_disk_temporal(store, windows)
            if quality_experiment and (
                len(plan.folds) != 5
                or tuple(configs) != ("xgboost", "lightgbm")
            ):
                raise PermissionError("Quality experiment requires five folds and both models")
            if checkpoint is not None and (
                receipt.record_fingerprint != checkpoint["record_fingerprint"]
                or receipt.exclusion_fingerprint != checkpoint["exclusion_fingerprint"]
                or plan.identity != checkpoint["plan_identity"]
            ):
                raise PermissionError("Recovery source or temporal plan changed")
            journal = output_dir / JOURNAL_NAME
            if quality_experiment:
                initialize_quality_journal(
                    journal, code_revision=code_revision,
                    approval_sha256=approval_sha256,
                    source_sha256=windows.source_file_sha256,
                    record_fingerprint=receipt.record_fingerprint,
                    exclusion_fingerprint=receipt.exclusion_fingerprint,
                    plan_identity=plan.identity,
                    execution_id=supervisor.execution_id,
                    recovery_checkpoint_sha256=recovery_sha,
                )

            def checkpoint_pair(pair, model_report, artifacts) -> None:
                record_quality_pair(journal, pair=pair, report=model_report,
                                    artifacts=artifacts)
            report = {"status": "RESEARCH_CANDIDATE_ONLY", "dataset_id": dataset_id,
                      "execution_id": supervisor.execution_id,
                      "code_revision": code_revision,
                      "dataset_manifest_id": manifest.identity,
                      "source_file_sha256": receipt.source_file_sha256,
                      "feature_experiment_id": experiment_id,
                      "feature_store_reuse_sha256": feature_store_reuse_sha256,
                      "quality_recovery_checkpoint_sha256": recovery_sha,
                      "feature_set_id": receipt.feature_set_id,
                      "ingestion_receipt": asdict(receipt),
                      "excluded_reasons": store.exclusion_counts(),
                      "temporal_plan": asdict(plan), "holdout_evaluated": False,
                      "folds": []}
            for fold in plan.folds:
                fold_dir = output_dir / f"fold-{fold.number}"
                if quality_experiment:
                    family_reports = {}
                    for feature_family in FAMILIES:
                        family_reports[feature_family.name] = _run_fold_feature_family(
                            store, fold, dataset_id=dataset_id, receipt=receipt,
                            folder=fold_dir / feature_family.name,
                            selected_features=feature_family.selected_features,
                            configs=configs, approval=approval, output_dir=output_dir,
                            python_executable=python_executable,
                            early_stop_metric="average_precision",
                            holdout_start=plan.holdout_window[0],
                            before_first_fit=claim_quality_once,
                            feature_family_name=feature_family.name,
                            reused_pairs=(checkpoint["completed"] if checkpoint else None),
                            reused_root=(quality_recovery_checkpoint_path.parent
                                         if checkpoint else None),
                            on_pair_completed=checkpoint_pair,
                        )
                    fold_report = {"number": fold.number,
                                   "class_support": asdict(fold),
                                   "families": family_reports}
                else:
                    baseline = _run_fold_feature_family(
                        store, fold, dataset_id=dataset_id, receipt=receipt,
                        folder=fold_dir, selected_features=(), configs=configs,
                        approval=approval, output_dir=output_dir,
                        python_executable=python_executable,
                        early_stop_metric="logloss",
                        holdout_start=plan.holdout_window[0],
                    )
                    fold_report = {"number": fold.number,
                                   "class_support": asdict(fold),
                                   "feature_names": baseline["feature_names"],
                                   "models": baseline["models"]}
                report["folds"].append(fold_report)
            if quality_experiment:
                report["model_stability"] = {
                    feature_family.name: {
                        model_family: summarize_fold_stability(tuple(
                            fold["families"][feature_family.name]["models"][
                                model_family]["validation_metrics"]
                            for fold in report["folds"]
                        )) for model_family in configs
                    } for feature_family in FAMILIES
                }
            else:
                report["model_stability"] = {
                    model_family: summarize_fold_stability(tuple(
                        fold["models"][model_family]["validation_metrics"]
                        for fold in report["folds"]
                    )) for model_family in configs
                }
            if quality_experiment:
                if not quality_claimed:
                    claim_quality_once()
                validate_quality_consumption(
                    root, approval_sha256, approval,
                    execution_id=supervisor.execution_id, output_dir=output_dir,
                )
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
