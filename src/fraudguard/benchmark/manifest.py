"""Candidate model and bounded experiment plans; neither grants production approval."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraudguard.benchmark.features import FEATURE_SETS, REGISTRY


class CandidateModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    manifest_version: Literal["1"] = "1"
    model_id: str
    model_version: str
    dataset_id: str
    dataset_file_sha256: str
    feature_set_id: str
    feature_set_version: Literal["1"] = "1"
    ordered_features: tuple[str, ...]
    ordered_types: tuple[str, ...]
    preprocessing_config_id: str
    evaluation_protocol: Literal["RESTRICTED_RETROSPECTIVE_V1"]
    evaluation_manifest_id: str
    mapping_config_id: str
    source_url: str
    hyperparameters: dict[str, float | int]
    seed: int = Field(ge=0)
    train_last_source_bin: str
    holdout_first_source_bin: str
    threshold_policy: Literal["NOT_SELECTED", "VALIDATION_ONLY"] = "NOT_SELECTED"
    calibration_policy: Literal["NOT_FITTED", "VALIDATION_ONLY"] = "NOT_FITTED"
    runtime_environment: str
    approval_status: Literal["PENDING_REVIEW"] = "PENDING_REVIEW"
    usage_restriction: Literal["RESEARCH_ONLY_NO_PRODUCTION"] = "RESEARCH_ONLY_NO_PRODUCTION"

    @model_validator(mode="after")
    def validate_candidate(self) -> "CandidateModelManifest":
        if self.dataset_id not in FEATURE_SETS or self.feature_set_id != FEATURE_SETS[
            self.dataset_id
        ]:
            raise ValueError("Dataset-specific FeatureSet mismatch")
        allowed = {item.feature_id: item.data_type for item in REGISTRY
                   if item.dataset_id == self.dataset_id}
        if (not self.ordered_features or len(set(self.ordered_features)) != len(
            self.ordered_features
        ) or len(self.ordered_features) != len(self.ordered_types)
            or any(allowed.get(name) != kind for name, kind in zip(
                self.ordered_features, self.ordered_types, strict=False
            ))):
            raise ValueError("Invalid ordered benchmark feature schema")
        for value in (self.dataset_file_sha256, self.preprocessing_config_id,
                      self.evaluation_manifest_id, self.mapping_config_id):
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError("Expected lowercase SHA-256 identity")
        if any(not value or value != value.strip() for value in (
            self.model_id, self.model_version, self.source_url,
            self.train_last_source_bin, self.holdout_first_source_bin,
            self.runtime_environment,
        )):
            raise ValueError("Missing candidate provenance")
        return self

    @property
    def identity(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                             separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    purpose: Literal["TEMPORAL_VALIDATION_ONLY"] = "TEMPORAL_VALIDATION_ONLY"
    max_trials: int = Field(default=20, ge=1, le=50)
    max_seconds: int = Field(default=3600, ge=1, le=14400)
    seed: int = Field(default=17, ge=0)
    optimize_metric: Literal["average_precision"] = "average_precision"
    use_final_holdout: Literal[False] = False
