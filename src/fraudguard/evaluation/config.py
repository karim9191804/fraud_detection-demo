"""Versioned UTC temporal evaluation configuration."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fraudguard.evaluation.cold_start import COHORT_NAMES, COHORT_NAMES_V1


class TemporalEvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: Literal["1", "2"] = "1"
    dataset_id: str
    dataset_provenance: str
    dataset_schema_version: str
    feature_set_id: str
    feature_set_version: str
    feature_execution_config_id: str
    source_binding_id: str | None = None
    source_feed: str | None = None
    target_definition: str
    mode: Literal["expanding", "rolling"] = "expanding"
    folds: int = Field(default=5, ge=1)
    min_train_seconds: int = Field(gt=0)
    validation_seconds: int = Field(gt=0)
    gap_seconds: int = Field(default=0, ge=0)
    purge_seconds: int = Field(default=0, ge=0)
    embargo_seconds: int = Field(default=0, ge=0)
    rolling_train_seconds: int | None = Field(default=None, gt=0)
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    random_seed: int = 0
    label_policy: Literal["confirmed_available_by_train_cutoff"] = (
        "confirmed_available_by_train_cutoff"
    )
    transaction_observation_protocol_version: Literal["1", "2"] = "1"
    label_observation_protocol_version: Literal["1", "2"] = "1"
    coverage_observation_protocol_version: Literal["1", "2"] = "1"
    enabled_cohorts: tuple[str, ...] = COHORT_NAMES_V1

    @field_validator("holdout_start_utc", "holdout_end_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("Split boundaries must be explicit UTC")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def check_config(self) -> "TemporalEvaluationConfig":
        if self.dataset_schema_version == "2" and self.enabled_cohorts == COHORT_NAMES_V1:
            object.__setattr__(self, "enabled_cohorts", COHORT_NAMES)
        if self.holdout_start_utc >= self.holdout_end_utc:
            raise ValueError("Invalid final holdout interval")
        if self.mode == "rolling" and (
            self.rolling_train_seconds is None
            or self.rolling_train_seconds < self.min_train_seconds
        ):
            raise ValueError("Rolling mode needs a training span at least the minimum")
        if self.mode == "expanding" and self.rolling_train_seconds is not None:
            raise ValueError("Expanding mode cannot specify a rolling span")
        if any(not value or value != value.strip() for value in (
            self.dataset_id, self.dataset_provenance, self.dataset_schema_version,
            self.feature_set_id, self.feature_set_version, self.target_definition,
        )):
            raise ValueError("Dataset, feature, and target identifiers are required")
        if len(self.feature_execution_config_id) != 64 or any(
            character not in "0123456789abcdef" for character in self.feature_execution_config_id
        ):
            raise ValueError("Invalid feature execution configuration identity")
        if self.dataset_schema_version == "2":
            if self.protocol_version != "2" or self.source_feed is None:
                raise ValueError("Schema-2 evaluation requires protocol 2 and a source feed")
            if not self.source_feed or self.source_feed != self.source_feed.strip():
                raise ValueError("Invalid source feed")
            if self.source_binding_id is None or len(self.source_binding_id) != 64 or any(
                character not in "0123456789abcdef" for character in self.source_binding_id
            ):
                raise ValueError("Schema-2 evaluation requires a source binding identity")
        elif self.source_binding_id is not None or self.source_feed is not None:
            raise ValueError("Source binding only applies to schema-2 evaluation")
        if (not self.enabled_cohorts or len(set(self.enabled_cohorts)) != len(self.enabled_cohorts)
            or any(name not in COHORT_NAMES for name in self.enabled_cohorts)):
            raise ValueError("Enabled cohorts must be unique recognized definitions")
        if self.protocol_version == "1" and any(version != "1" for version in (
            self.transaction_observation_protocol_version,
            self.label_observation_protocol_version,
            self.coverage_observation_protocol_version,
        )):
            raise ValueError("Observation protocol 2 requires evaluation protocol 2")
        return self

    @property
    def identity(self) -> str:
        payload = self.model_dump(mode="json")
        if self.protocol_version == "1":
            for field in (
                "transaction_observation_protocol_version",
                "label_observation_protocol_version",
                "coverage_observation_protocol_version",
            ):
                payload.pop(field)
        if self.dataset_schema_version != "2":
            payload.pop("source_binding_id")
            payload.pop("source_feed")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
