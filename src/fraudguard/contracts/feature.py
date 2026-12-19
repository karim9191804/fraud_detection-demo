"""Versioned feature output with explicit availability and coverage."""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator


class FeatureStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    MISSING_INPUT = "MISSING_INPUT"
    HISTORY_UNAVAILABLE = "HISTORY_UNAVAILABLE"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CoverageStatus(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


class CoverageMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    status: CoverageStatus
    window_start: datetime
    window_end: datetime
    covered_from: datetime | None = None
    covered_until: datetime | None = None
    known_at: datetime | None = None


class FeatureValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    feature_id: str
    feature_version: str
    value: Decimal | int | str | bool | None
    status: FeatureStatus
    missing_inputs: tuple[str, ...] = ()
    coverage: CoverageMetadata | None = None

    @model_validator(mode="after")
    def check_value(self) -> "FeatureValue":
        if (self.status is FeatureStatus.AVAILABLE) != (self.value is not None):
            raise ValueError("Only available features may contain a value")
        return self


class FeatureResult(BaseModel):
    """Ordered model input candidate; contains no labels, scores, or decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    bank_namespace: str
    transaction_id: str
    feature_set_id: str
    feature_set_version: str
    decision_cutoff: datetime
    features: tuple[FeatureValue, ...]

    @model_validator(mode="after")
    def check_unique_features(self) -> "FeatureResult":
        ids = [item.feature_id for item in self.features]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate feature in result")
        return self

    def by_id(self, feature_id: str) -> FeatureValue:
        return next(item for item in self.features if item.feature_id == feature_id)
