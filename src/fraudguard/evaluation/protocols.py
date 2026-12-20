"""Future model integration interfaces; no model is fitted here."""

from enum import StrEnum
from typing import Protocol

from fraudguard.contracts.feature import FeatureResult


class ModelFamily(StrEnum):
    LOGISTIC_REGRESSION = "LOGISTIC_REGRESSION"
    RANDOM_FOREST = "RANDOM_FOREST"
    XGBOOST = "XGBOOST"
    LIGHTGBM = "LIGHTGBM"
    CATBOOST = "CATBOOST"
    GNN = "GNN"
    HYBRID = "HYBRID"


class ProbabilityEvaluator(Protocol):
    family: ModelFamily
    feature_set_id: str
    feature_set_version: str
    feature_execution_config_id: str

    def predict_probabilities(self, features: tuple[FeatureResult, ...]) -> tuple[float, ...]: ...
