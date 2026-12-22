"""Disabled-by-default temporal boosting plans and synthetic-only execution."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraudguard.benchmark.contracts import Value
from fraudguard.benchmark.features import FEATURE_SETS
from fraudguard.benchmark.indexed_store import IngestReceipt, fingerprint_exclusions
from fraudguard.benchmark.metrics import evaluate_binary
from fraudguard.benchmark.preprocessing import (
    FittedPreprocessor,
    PreprocessConfig,
    fit_for_fold,
    select_training_rows,
)
from fraudguard.benchmark.temporal import BenchmarkFold, BenchmarkManifest


class BoostingRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["1"] = "1"
    dataset_id: Literal["paysim-v2", "ulb-creditcard-v3", "ibm-aml-hi-small-v8"]
    model_family: Literal["xgboost", "lightgbm"]
    device: Literal["cpu", "gpu"] = "cpu"
    seed: int = Field(default=17, ge=0)
    max_workers: int = Field(default=2, ge=1, le=8)
    max_training_seconds: int = Field(default=900, ge=1, le=14400)
    max_trials: int = Field(default=20, ge=1, le=50)
    early_stopping_rounds: int = Field(default=30, ge=1, le=200)
    class_weight: Literal["none", "training_ratio"] = "training_ratio"
    primary_metric: Literal["average_precision"] = "average_precision"
    run_mode: Literal["DISABLED", "SYNTHETIC_TEST"] = "DISABLED"
    hyperparameters: dict[str, float | int] = {}

    @model_validator(mode="after")
    def validate_parameters(self) -> "BoostingRunConfig":
        allowed = ({"n_estimators", "max_depth", "learning_rate"}
                   if self.model_family == "xgboost" else
                   {"n_estimators", "num_leaves", "learning_rate"})
        if set(self.hyperparameters) - allowed:
            raise ValueError("Unsupported boosting hyperparameter")
        if any(isinstance(value, bool) or not math.isfinite(value)
               or value <= 0 or value > 10000
               for value in self.hyperparameters.values()):
            raise ValueError("Unbounded boosting hyperparameter")
        if any(type(value) is not int or value > 1000 for name, value
               in self.hyperparameters.items() if name != "learning_rate"):
            raise ValueError("Tree hyperparameters require bounded integers")
        if self.hyperparameters.get("learning_rate", 0.1) > 1:
            raise ValueError("Learning rate exceeds one")
        return self

    @property
    def identity(self) -> str:
        encoded = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def library_parameters(config: BoostingRunConfig, *, class_weight_ratio: float
                       ) -> dict[str, object]:
    """Prepare future optional-library parameters without importing or fitting them."""
    if not math.isfinite(class_weight_ratio) or class_weight_ratio <= 0:
        raise ValueError("Class weight must come from supported training labels")
    common: dict[str, object] = {**config.hyperparameters, "random_state": config.seed,
                                 "n_jobs": config.max_workers,
                                 "scale_pos_weight": class_weight_ratio}
    if config.model_family == "xgboost":
        return {**common, "tree_method": "hist",
                "device": "cuda" if config.device == "gpu" else "cpu",
                "eval_metric": "aucpr",
                "early_stopping_rounds": config.early_stopping_rounds}
    return {**common, "device_type": "gpu" if config.device == "gpu" else "cpu",
            "metric": "average_precision"}


def bounded_search_candidates(config: BoostingRunConfig,
                              candidates: tuple[dict[str, float | int], ...]
                              ) -> tuple[BoostingRunConfig, ...]:
    """Validate a bounded validation-only search plan; never use the holdout."""
    if not candidates or len(candidates) > config.max_trials:
        raise ValueError("Hyperparameter search exceeds its trial budget")
    return tuple(BoostingRunConfig.model_validate({
        **config.model_dump(), "hyperparameters": candidate,
    }) for candidate in candidates)


@dataclass(frozen=True)
class FoldFitPlan:
    number: int
    train_rows: tuple[int, ...]
    validation_rows: tuple[int, ...]
    class_weight_ratio: float
    early_stopping_rounds: int


@dataclass(frozen=True)
class ExperimentPlan:
    identity: str
    dataset_id: str
    source_file_sha256: str
    feature_set_id: str
    split_config_id: str
    model_config_id: str
    exclusion_fingerprint: str
    folds: tuple[FoldFitPlan, ...]
    holdout_rows: tuple[int, ...]
    primary_metric: str = "average_precision"
    production_approved: bool = False


def plan_experiment(manifest: BenchmarkManifest, config: BoostingRunConfig,
                    labels_by_row: dict[int, int], *,
                    receipt: IngestReceipt) -> ExperimentPlan:
    if (not receipt.completed or receipt.dataset_id != manifest.dataset_id
        or receipt.source_file_sha256 != manifest.source_file_sha256
        or receipt.accepted_rows != len(manifest.ordered_source_rows)
        or receipt.excluded_rows != len(manifest.excluded_rows)
        or receipt.expected_source_rows != receipt.accepted_rows + receipt.excluded_rows
        or receipt.record_fingerprint != manifest.record_fingerprint
        or receipt.exclusion_fingerprint != fingerprint_exclusions(manifest.excluded_rows)):
        raise ValueError("Training plan requires a complete validated source receipt")
    if (manifest.dataset_id != config.dataset_id or len(manifest.folds) != 5
        or manifest.source_file_sha256 == ""
        or len(set(manifest.holdout_rows)) != len(manifest.holdout_rows)):
        raise ValueError("Benchmark and boosting configuration mismatch")
    holdout = set(manifest.holdout_rows)
    plans = []
    for fold in manifest.folds:
        if (not fold.train_rows or not fold.validation_rows
            or fold.train_last_bin >= fold.validation_first_bin
            or holdout.intersection((*fold.train_rows, *fold.validation_rows))
            or set(fold.train_rows).intersection(fold.validation_rows)):
            raise ValueError("Chronological fold or holdout contamination")
        train_labels = tuple(labels_by_row.get(row) for row in fold.train_rows)
        validation_labels = tuple(labels_by_row.get(row) for row in fold.validation_rows)
        if (set(train_labels) != {0, 1} or set(validation_labels) != {0, 1}
            or any(type(label) is not int for label in (*train_labels, *validation_labels))):
            raise ValueError("Chronological fold lacks confirmed source classes")
        positives = sum(train_labels)
        negatives = len(train_labels) - positives
        ratio = (negatives / positives if config.class_weight == "training_ratio" else 1.0)
        plans.append(FoldFitPlan(fold.number, fold.train_rows, fold.validation_rows,
                                 ratio, config.early_stopping_rounds))
    payload = (manifest.record_fingerprint, receipt.exclusion_fingerprint,
               manifest.config_id, config.identity,
               tuple((item.number, item.train_rows, item.validation_rows,
                      item.class_weight_ratio) for item in plans))
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    return ExperimentPlan(identity, config.dataset_id, manifest.source_file_sha256,
                          FEATURE_SETS[config.dataset_id], manifest.config_id,
                          config.identity, receipt.exclusion_fingerprint,
                          tuple(plans), manifest.holdout_rows)


class SyntheticEstimator(Protocol):
    def fit(self, train_features: tuple[tuple[float, ...], ...],
            train_labels: tuple[int, ...],
            validation_features: tuple[tuple[float, ...], ...],
            validation_labels: tuple[int, ...], *,
            parameters: dict[str, object]) -> None: ...

    def predict_proba(self, features: tuple[tuple[float, ...], ...]
                      ) -> tuple[tuple[float, float], ...]: ...


@dataclass(frozen=True)
class SyntheticFoldReport:
    fold_number: int
    experiment_id: str
    metrics: dict
    artifact_metadata: dict


def run_synthetic_fold(
    plan: ExperimentPlan,
    fold: BenchmarkFold,
    config: BoostingRunConfig,
    preprocessing: PreprocessConfig,
    features_by_row: dict[int, tuple[tuple[str, Value], ...]],
    labels_by_row: dict[int, int],
    estimator: SyntheticEstimator,
    *,
    synthetic_fixture: bool = False,
) -> SyntheticFoldReport:
    if config.run_mode != "SYNTHETIC_TEST" or not synthetic_fixture:
        raise PermissionError("Selected-dataset training remains disabled in Increment 7B.1")
    if (plan.model_config_id != config.identity or plan.dataset_id != config.dataset_id
        or not any(item.number == fold.number and item.train_rows == fold.train_rows
                   and item.validation_rows == fold.validation_rows for item in plan.folds)
        or set(plan.holdout_rows).intersection((*fold.train_rows, *fold.validation_rows))):
        raise ValueError("Fold does not match the frozen experiment plan")
    fitted: FittedPreprocessor = fit_for_fold(fold, features_by_row, preprocessing)
    selected_rows = select_training_rows(fold, labels_by_row, preprocessing, seed=config.seed)
    train_x = tuple(fitted.transform(features_by_row[row]) for row in selected_rows)
    train_y = tuple(labels_by_row[row] for row in selected_rows)
    validation_x = tuple(fitted.transform(features_by_row[row])
                         for row in fold.validation_rows)
    validation_y = tuple(labels_by_row[row] for row in fold.validation_rows)
    fit_plan = next(item for item in plan.folds if item.number == fold.number)
    positives = sum(train_y)
    negatives = len(train_y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Selected training rows require both source classes")
    fitted_weight_ratio = (negatives / positives
                           if config.class_weight == "training_ratio" else 1.0)
    parameters = {
        "model_family": config.model_family,
        "device": config.device,
        "seed": config.seed,
        "max_workers": config.max_workers,
        "max_training_seconds": config.max_training_seconds,
        "early_stopping_rounds": fit_plan.early_stopping_rounds,
        "class_weight_ratio": fitted_weight_ratio,
        "hyperparameters": dict(config.hyperparameters),
        "library_parameters": library_parameters(
            config, class_weight_ratio=fitted_weight_ratio,
        ),
    }
    estimator.fit(train_x, train_y, validation_x, validation_y,
                  parameters=parameters)
    probabilities = tuple(float(pair[1]) for pair in estimator.predict_proba(validation_x))
    metrics = evaluate_binary(validation_y, probabilities)
    metadata = {**fitted.artifact_metadata(), "experiment_id": plan.identity,
                "model_config_id": config.identity, "fold_number": fold.number,
                "ready_for_production": False}
    return SyntheticFoldReport(fold.number, plan.identity, metrics, metadata)
