"""Versioned feature output with explicit availability and coverage."""

import hashlib
import json
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.core.temporal_provenance import load_zone_with_provenance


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


class FeatureExecutionConfig(BaseModel):
    """Immutable execution policy identified independently from the FeatureSet."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["1"] = "1"
    timezone_name: str = "UTC"
    decimal_precision: Literal[96] = 96
    statistical_decimal_places: Literal[12] = 12
    rounding_mode: Literal["ROUND_HALF_EVEN"] = "ROUND_HALF_EVEN"
    history_status: Literal["POSTED"] = "POSTED"
    window_boundary: Literal["[start,end)"] = "[start,end)"
    equal_time_policy: Literal["EXCLUDE"] = "EXCLUDE"

    @field_validator("timezone_name")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        if not value:
            raise ValueError("Feature timezone is required")
        try:
            return ZoneInfo(value).key
        except (ZoneInfoNotFoundError, ValueError, TypeError):
            raise ValueError("Unknown IANA feature timezone") from None

    @property
    def identity(self) -> str:
        serialized = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class FeatureExecutionConfigV2(FeatureExecutionConfig):
    """Opt-in v2 policy binding feature time to the actual loaded IANA zone bytes."""

    version: Literal["2"] = "2"
    tzdb_source: str
    tzdb_sha256: str | None
    tzdata_package_version: str | None = None
    tzdb_verified: bool

    @model_validator(mode="after")
    def check_provenance(self) -> "FeatureExecutionConfigV2":
        if self.tzdb_verified:
            if (not self.tzdb_source or self.tzdb_source == "UNVERIFIED"
                or self.tzdb_sha256 is None or len(self.tzdb_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.tzdb_sha256)):
                raise ValueError("Verified timezone requires a source and SHA-256 fingerprint")
        elif self.tzdb_source != "UNVERIFIED" or self.tzdb_sha256 is not None:
            raise ValueError("Unverified timezone must be marked explicitly")
        return self

    @classmethod
    def from_runtime(cls, timezone_name: str = "UTC") -> "FeatureExecutionConfigV2":
        _, provenance = load_zone_with_provenance(timezone_name)
        return cls(
            timezone_name=timezone_name, tzdb_source=provenance.source,
            tzdb_sha256=provenance.sha256,
            tzdata_package_version=provenance.tzdata_package_version,
            tzdb_verified=provenance.verified,
        )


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
    feature_timezone: str
    execution_config: FeatureExecutionConfig | FeatureExecutionConfigV2
    execution_config_id: str
    decision_cutoff: datetime
    features: tuple[FeatureValue, ...]

    @model_validator(mode="after")
    def check_unique_features(self) -> "FeatureResult":
        ids = [item.feature_id for item in self.features]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate feature in result")
        if self.feature_timezone != self.execution_config.timezone_name:
            raise ValueError("Feature timezone does not match execution configuration")
        if self.execution_config_id != self.execution_config.identity:
            raise ValueError("Execution configuration identity mismatch")
        return self

    def by_id(self, feature_id: str) -> FeatureValue:
        return next(item for item in self.features if item.feature_id == feature_id)

    @property
    def manifest_compatibility_key(self) -> tuple[str, str, str]:
        """Future manifests must match all three values before consuming this result."""
        return self.feature_set_id, self.feature_set_version, self.execution_config_id
