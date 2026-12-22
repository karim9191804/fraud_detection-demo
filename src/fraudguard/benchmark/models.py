"""Optional experiment model interface; production and dataset fitting stay disabled."""

from importlib import import_module
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_MODULES = {
    "logistic_regression": ("sklearn.linear_model", "LogisticRegression"),
    "random_forest": ("sklearn.ensemble", "RandomForestClassifier"),
    "xgboost": ("xgboost", "XGBClassifier"),
    "lightgbm": ("lightgbm", "LGBMClassifier"),
    "catboost": ("catboost", "CatBoostClassifier"),
}
ALLOWED_PARAMS = {
    "logistic_regression": {"C"},
    "random_forest": {"n_estimators", "max_depth", "min_samples_leaf"},
    "xgboost": {"n_estimators", "max_depth", "learning_rate"},
    "lightgbm": {"n_estimators", "num_leaves", "learning_rate"},
    "catboost": {"iterations", "depth", "learning_rate"},
}


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    model_name: Literal["logistic_regression", "random_forest", "xgboost",
                        "lightgbm", "catboost"] = "logistic_regression"
    seed: int = Field(default=17, ge=0)
    max_workers: int = Field(default=2, ge=1, le=8)
    max_training_seconds: int = Field(default=300, ge=1, le=3600)
    hyperparameters: dict[str, float | int] = {}
    class_weight: Literal["none", "balanced"] = "none"
    fit_mode: Literal["DISABLED", "SYNTHETIC_TEST"] = "DISABLED"

    @model_validator(mode="after")
    def validate_parameters(self) -> "ModelConfig":
        if set(self.hyperparameters) - ALLOWED_PARAMS[self.model_name]:
            raise ValueError("Unsupported model hyperparameter")
        if self.class_weight == "balanced" and self.model_name not in {
            "logistic_regression", "random_forest"
        }:
            raise ValueError("Balanced class weights require an explicitly supported model")
        if any(isinstance(value, bool) or value <= 0 or value > 10000
               for value in self.hyperparameters.values()):
            raise ValueError("Hyperparameter outside bounded positive range")
        integer_params = {"n_estimators", "max_depth", "min_samples_leaf",
                          "num_leaves", "iterations", "depth"}
        if any(type(value) is not int or value > 1000 for name, value
               in self.hyperparameters.items() if name in integer_params):
            raise ValueError("Tree counts and depths require bounded integers")
        if any(value > 1 for name, value in self.hyperparameters.items()
               if name == "learning_rate"):
            raise ValueError("Learning rate cannot exceed one")
        return self


class BenchmarkModel:
    """Lazy optional dependency wrapper with explicit synthetic-only fit gate."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._estimator = None

    def _create(self):
        module_name, class_name = MODEL_MODULES[self.config.model_name]
        try:
            estimator_class = getattr(import_module(module_name), class_name)
        except (ImportError, AttributeError) as error:
            raise RuntimeError("Install requirements-benchmark.optional.txt separately") from error
        params = dict(self.config.hyperparameters)
        if self.config.model_name == "logistic_regression":
            params.update(random_state=self.config.seed, max_iter=500,
                          class_weight=("balanced" if self.config.class_weight == "balanced"
                                        else None))
        elif self.config.model_name == "random_forest":
            params.update(random_state=self.config.seed, n_jobs=self.config.max_workers,
                          class_weight=("balanced" if self.config.class_weight == "balanced"
                                        else None))
        elif self.config.model_name == "xgboost":
            params.update(random_state=self.config.seed, n_jobs=self.config.max_workers,
                          eval_metric="logloss")
        elif self.config.model_name == "lightgbm":
            params.update(random_state=self.config.seed, n_jobs=self.config.max_workers,
                          verbose=-1)
        else:
            params.update(random_seed=self.config.seed, thread_count=self.config.max_workers,
                          verbose=False, allow_writing_files=False)
        return estimator_class(**params)

    def fit(self, features, labels, *, synthetic_fixture: bool = False) -> "BenchmarkModel":
        if self.config.fit_mode != "SYNTHETIC_TEST" or not synthetic_fixture:
            raise PermissionError("Dataset model training is disabled in Increment 7A")
        self._estimator = self._create()
        self._estimator.fit(features, labels)
        return self

    def predict(self, features):
        if self._estimator is None:
            raise RuntimeError("Model is not fitted")
        return self._estimator.predict(features)

    def predict_proba(self, features):
        if self._estimator is None:
            raise RuntimeError("Model is not fitted")
        return self._estimator.predict_proba(features)

    def artifact_metadata(self) -> dict:
        return {"model_name": self.config.model_name, "seed": self.config.seed,
                "fit_mode": self.config.fit_mode,
                "ready_for_production": False}
