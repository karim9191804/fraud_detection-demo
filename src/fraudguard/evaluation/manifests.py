"""Immutable reproducible fold assignments; indices reference a fingerprinted snapshot."""

import hashlib
import json
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ExclusionRecord(BaseModel):
    """Index in the fingerprinted sorted snapshot and stable eligibility reasons."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    index: int = Field(ge=0)
    reasons: tuple[str, ...] = Field(min_length=1)


class FoldManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    number: int
    train_start_utc: datetime
    train_end_utc: datetime
    validation_start_utc: datetime
    validation_end_utc: datetime
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    train_candidate_indices: tuple[int, ...]
    validation_partition_indices: tuple[int, ...]
    excluded_training: tuple[ExclusionRecord, ...]
    excluded_validation: tuple[ExclusionRecord, ...]
    purged_indices: tuple[int, ...]
    gap_indices: tuple[int, ...]
    embargo_indices: tuple[int, ...]
    excluded_unavailable_label_indices: tuple[int, ...]
    cohort_counts: tuple[tuple[str, int], ...]
    cohort_overlaps: tuple[tuple[str, str, int], ...]


class EvaluationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: str
    dataset_id: str
    dataset_fingerprint: str
    dataset_schema_version: str
    dataset_provenance: str
    feature_set_id: str
    feature_set_version: str
    feature_execution_config_id: str
    source_binding_id: str | None = None
    source_feed: str | None = None
    evaluation_config_id: str
    target_definition: str
    label_policy: str
    transaction_observation_protocol_version: str = "1"
    label_observation_protocol_version: str = "1"
    coverage_observation_protocol_version: str = "1"
    observation_fingerprints: tuple[tuple[str, str], ...] = ()
    random_seed: int
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    holdout_indices: tuple[int, ...]
    holdout_partition_indices: tuple[int, ...]
    excluded_holdout: tuple[ExclusionRecord, ...]
    cohort_definition_version: str
    cohort_definitions: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    folds: tuple[FoldManifest, ...]

    @property
    def identity(self) -> str:
        payload = self.model_dump(mode="json")
        if self.protocol_version == "1":
            for field in (
                "transaction_observation_protocol_version",
                "label_observation_protocol_version",
                "coverage_observation_protocol_version",
                "observation_fingerprints",
            ):
                payload.pop(field)
        if self.dataset_schema_version != "2":
            payload.pop("source_binding_id")
            payload.pop("source_feed")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
