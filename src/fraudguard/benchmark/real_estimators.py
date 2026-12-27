"""Optional native XGBoost/LightGBM fit worker for approved research runs."""

import importlib.metadata
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fraudguard.benchmark.metrics import evaluate_binary
from fraudguard.datasets.manifest import sha256_file


@dataclass(frozen=True)
class NativeFitRequest:
    family: Literal["xgboost", "lightgbm"]
    device: Literal["cpu", "gpu"]
    seed: int
    workers: int
    rounds: int
    early_stopping_rounds: int
    class_weight_ratio: float
    feature_names: tuple[str, ...]
    train_x: Path
    train_y: Path
    early_x: Path
    early_y: Path
    validation_x: Path
    validation_y: Path
    model_path: Path
    result_path: Path
    hyperparameters: dict[str, float | int] = field(default_factory=dict)
    early_stop_metric: Literal["logloss", "average_precision"] = "logloss"

    def __post_init__(self) -> None:
        if (self.family not in ("xgboost", "lightgbm")
            or self.device not in ("cpu", "gpu")
            or type(self.seed) is not int or self.seed < 0
            or type(self.workers) is not int or not 1 <= self.workers <= 8
            or type(self.rounds) is not int or not 2 <= self.rounds <= 10000
            or type(self.early_stopping_rounds) is not int
            or not 1 <= self.early_stopping_rounds < self.rounds
            or not math.isfinite(self.class_weight_ratio) or self.class_weight_ratio <= 0
            or type(self.early_stop_metric) is not str
            or self.early_stop_metric not in {"logloss", "average_precision"}
            or not self.feature_names or len(set(self.feature_names)) != len(self.feature_names)
            or any(not name or name in {"Class", "isFraud", "Is Laundering"}
                   for name in self.feature_names)):
            raise ValueError("Invalid native fit request")
        allowed = ({"max_depth", "learning_rate", "min_child_weight", "subsample",
                    "colsample_bytree", "reg_alpha", "reg_lambda"}
                   if self.family == "xgboost" else
                   {"num_leaves", "max_depth", "learning_rate", "min_child_samples",
                    "feature_fraction", "bagging_fraction", "reg_alpha", "reg_lambda"})
        if set(self.hyperparameters) - allowed:
            raise ValueError("Unsupported native hyperparameter")
        for name, value in self.hyperparameters.items():
            if (isinstance(value, bool) or not isinstance(value, int | float)
                or not math.isfinite(value)):
                raise ValueError("Invalid native hyperparameter value")
            if name in {"max_depth", "num_leaves", "min_child_samples"}:
                if type(value) is not int or not 1 <= value <= 1024:
                    raise ValueError("Invalid tree size")
            elif name in {"learning_rate", "subsample", "colsample_bytree",
                          "feature_fraction", "bagging_fraction"}:
                if not 0 < value <= 1:
                    raise ValueError("Invalid boosting fraction")
            elif not 0 <= value <= 10000:
                raise ValueError("Invalid regularization or child weight")


def native_parameters(request: NativeFitRequest) -> dict[str, object]:
    """Build exactly the parameters passed to the selected native train API."""
    if request.family == "xgboost":
        return {"objective": "binary:logistic",
                "eval_metric": ("aucpr" if request.early_stop_metric == "average_precision"
                                else "logloss"),
                "tree_method": "hist", "device": "cuda" if request.device == "gpu" else "cpu",
                "seed": request.seed, "nthread": request.workers,
                "scale_pos_weight": request.class_weight_ratio,
                **request.hyperparameters}
    return {"objective": "binary",
            "metric": ("average_precision" if request.early_stop_metric == "average_precision"
                       else "binary_logloss"),
            "device_type": "gpu" if request.device == "gpu" else "cpu",
            "seed": request.seed, "num_threads": request.workers,
            "scale_pos_weight": request.class_weight_ratio,
            "verbosity": -1, "deterministic": request.device == "cpu",
            **request.hyperparameters}


def _load_matrix(path: Path, *, columns: int):
    import numpy as np

    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[1] != columns or not np.isfinite(matrix).all():
        raise ValueError("Invalid or non-finite model matrix")
    return matrix


def _load_labels(path: Path, *, rows: int):
    import numpy as np

    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    if (labels.ndim != 1 or labels.shape[0] != rows
        or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Invalid model labels")
    return labels


def predict_saved_native(family: Literal["xgboost", "lightgbm"], model_path: Path,
                         matrix, *, tree_count: int, feature_names: tuple[str, ...],
                         expected_sha256: str):
    """Infer with exactly the validated tree count, including after model reload."""
    import numpy as np

    if (family not in ("xgboost", "lightgbm")
        or type(tree_count) is not int or tree_count < 1
        or not feature_names or len(set(feature_names)) != len(feature_names)
        or len(expected_sha256) != 64
        or sha256_file(model_path) != expected_sha256):
        raise ValueError("Unverified native model or tree selection")
    values = np.asarray(matrix, dtype="float32")
    if (values.ndim != 2 or values.shape[1] != len(feature_names)
        or not np.isfinite(values).all()):
        raise ValueError("Invalid saved-model feature matrix")
    native_names = [f"f{index}" for index in range(len(feature_names))]
    if family == "xgboost":
        import xgboost as xgb

        model = xgb.Booster(model_file=str(model_path))
        if (model.num_boosted_rounds() < tree_count
            or model.feature_names != native_names):
            raise ValueError("XGBoost artifact differs from validated feature schema")
        probabilities = model.predict(
            xgb.DMatrix(values, feature_names=native_names),
            iteration_range=(0, tree_count),
        )
    else:
        import lightgbm as lgb

        model = lgb.Booster(model_file=str(model_path))
        if (model.num_trees() < tree_count
            or model.feature_name() != native_names):
            raise ValueError("LightGBM artifact differs from validated feature schema")
        probabilities = model.predict(values, num_iteration=tree_count)
    result = np.asarray(probabilities, dtype="float64")
    if (result.shape != (len(values),)
        or not np.isfinite(result).all()
        or not ((result >= 0) & (result <= 1)).all()):
        raise RuntimeError("Invalid reloaded native probabilities")
    return result


def fit_native(request: NativeFitRequest) -> dict:
    """Fit on train, stop on inner chronology, evaluate outer validation only."""
    import numpy as np

    print(f"native fit started: {request.family}", flush=True)

    columns = len(request.feature_names)
    train_x = _load_matrix(request.train_x, columns=columns)
    early_x = _load_matrix(request.early_x, columns=columns)
    validation_x = _load_matrix(request.validation_x, columns=columns)
    train_y = _load_labels(request.train_y, rows=len(train_x))
    early_y = _load_labels(request.early_y, rows=len(early_x))
    validation_y = _load_labels(request.validation_y, rows=len(validation_x))
    if (len(train_x) == 0 or len(early_x) == 0 or len(validation_x) == 0
        or set(int(value) for value in train_y) != {0, 1}
        or set(int(value) for value in early_y) != {0, 1}
        or set(int(value) for value in validation_y) != {0, 1}):
        raise ValueError("Chronological train, inner stop and outer validation need both classes")
    if request.model_path.exists() or request.result_path.exists():
        raise ValueError("Native artifacts require new private paths")
    native_names = [f"f{index}" for index in range(columns)]

    if request.family == "xgboost":
        import xgboost as xgb

        params = native_parameters(request)
        model = xgb.train(params, xgb.DMatrix(train_x, label=train_y,
                                              feature_names=native_names),
                          num_boost_round=request.rounds,
                          evals=[(xgb.DMatrix(early_x, label=early_y,
                                              feature_names=native_names),
                                  "inner_stop")],
                          early_stopping_rounds=request.early_stopping_rounds,
                          verbose_eval=False)
        print("native fit completed: xgboost", flush=True)
        best_iteration = int(model.best_iteration) + 1
        outer = xgb.DMatrix(validation_x, feature_names=native_names)
        probabilities = model.predict(outer, iteration_range=(0, best_iteration))
        model.save_model(request.model_path)
    else:
        import lightgbm as lgb

        params = native_parameters(request)
        model = lgb.train(params, lgb.Dataset(train_x, label=train_y,
                                              feature_name=native_names),
                          num_boost_round=request.rounds,
                          valid_sets=[lgb.Dataset(early_x, label=early_y,
                                                  reference=None,
                                                  feature_name=native_names)],
                          valid_names=["inner_stop"],
                          callbacks=[lgb.early_stopping(request.early_stopping_rounds,
                                                        verbose=False)])
        print("native fit completed: lightgbm", flush=True)
        best_iteration = int(model.best_iteration)
        probabilities = model.predict(validation_x, num_iteration=best_iteration)
        model.save_model(str(request.model_path), num_iteration=best_iteration)

    reloaded = predict_saved_native(
        request.family, request.model_path, validation_x,
        tree_count=best_iteration, feature_names=request.feature_names,
        expected_sha256=sha256_file(request.model_path),
    )

    probabilities = np.asarray(probabilities, dtype="float64")
    reloaded = np.asarray(reloaded, dtype="float64")
    if (probabilities.shape != (len(validation_x),)
        or not np.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
        or not np.allclose(probabilities, reloaded, atol=1e-8, rtol=0)):
        request.model_path.unlink(missing_ok=True)
        raise RuntimeError("Invalid probability or artifact reload parity")
    scores = tuple(float(value) for value in probabilities)
    class_support = {}
    for role, labels in (("train", train_y), ("inner_stop", early_y),
                         ("outer_validation", validation_y)):
        positive = int(np.count_nonzero(labels))
        class_support[role] = {"positive": positive,
                               "negative": len(labels) - positive}
    report = {
        "family": request.family,
        "device_requested": request.device,
        "device_used": request.device,
        "class_order": (0, 1),
        "class_support": class_support,
        "best_iteration": best_iteration,
        "feature_names": request.feature_names,
        "validation_probabilities": scores,
        "validation_metrics": evaluate_binary(
            tuple(int(value) for value in validation_y), scores),
        "reload_max_abs_error": float(np.max(np.abs(probabilities - reloaded))),
        "library_version": importlib.metadata.version(request.family),
        "numpy_version": np.__version__,
        "model_bytes": request.model_path.stat().st_size,
        "hyperparameters": request.hyperparameters,
        "class_weight_ratio": request.class_weight_ratio,
        "early_stop_metric": request.early_stop_metric,
        "native_parameters": params,
    }
    request.result_path.write_text(json.dumps(report, sort_keys=True, indent=2),
                                   encoding="utf-8")
    return report


def _main() -> None:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for key in ("train_x", "train_y", "early_x", "early_y", "validation_x",
                "validation_y", "model_path", "result_path"):
        payload[key] = Path(payload[key])
    payload["feature_names"] = tuple(payload["feature_names"])
    fit_native(NativeFitRequest(**payload))


if __name__ == "__main__":
    _main()
