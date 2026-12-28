"""External, dataset-specific authorization gate for research training runs."""

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraudguard.datasets.manifest import DatasetManifest


class ExecutionApproval(BaseModel):
    """Owner-supplied record; its SHA-256 must be supplied independently at runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["1"] = "1"
    status: Literal["APPROVED"]
    scope: Literal["RESEARCH_ONLY"]
    dataset_id: str
    code_revision: str
    dataset_manifest_id: str
    source_file_sha256: str
    expected_source_rows: int = Field(ge=1)
    split_config_id: str
    allowed_models: tuple[Literal["xgboost", "lightgbm"], ...]
    model_config_ids: dict[Literal["xgboost", "lightgbm"], str]
    max_rss_mb: int = Field(ge=256, le=131072)
    max_scratch_mb: int = Field(ge=256, le=1048576)
    max_training_seconds: int = Field(ge=1, le=14400)
    max_pipeline_seconds: int = Field(default=14400, ge=1, le=28800)
    max_workers: int = Field(ge=1, le=8)
    owner_approval_reference: str
    legal_clearance_reference: str
    acquisition_lineage_reference: str
    kaggle_private_execution: bool
    private_local_execution: bool = False
    feature_experiment_id: str = "baseline-v1"
    feature_store_reuse_sha256: str | None = None
    quality_recovery_checkpoint_sha256: str | None = None
    quality_original_approval_sha256: str | None = None

    @model_validator(mode="after")
    def validate_record(self) -> "ExecutionApproval":
        hashes = (self.dataset_manifest_id, self.source_file_sha256, self.split_config_id,
                  *self.model_config_ids.values())
        if (len(self.code_revision) != 40
            or any(char not in "0123456789abcdef" for char in self.code_revision)
            or any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
                   for value in hashes)
            or not self.allowed_models or len(set(self.allowed_models)) != len(self.allowed_models)
            or set(self.model_config_ids) != set(self.allowed_models)
            or any(not value.strip() for value in (
                self.owner_approval_reference, self.legal_clearance_reference,
                self.acquisition_lineage_reference,
            ))
            or self.kaggle_private_execution == self.private_local_execution):
            raise ValueError("Incomplete research execution authorization")
        if (self.feature_experiment_id != "baseline-v1"
            and (len(self.feature_experiment_id) != 64
                 or any(char not in "0123456789abcdef"
                        for char in self.feature_experiment_id))):
            raise ValueError("Invalid feature experiment authorization")
        if (self.feature_store_reuse_sha256 is not None
            and (self.feature_experiment_id == "baseline-v1"
                 or len(self.feature_store_reuse_sha256) != 64
                 or any(char not in "0123456789abcdef"
                        for char in self.feature_store_reuse_sha256))):
            raise ValueError("Invalid feature-store reuse authorization")
        recovery = (self.quality_recovery_checkpoint_sha256,
                    self.quality_original_approval_sha256)
        if (any(value is not None for value in recovery)
            and (self.feature_experiment_id == "baseline-v1"
                 or any(value is None or len(value) != 64
                        or any(char not in "0123456789abcdef" for char in value)
                        for value in recovery))):
            raise ValueError("Invalid quality recovery authorization")
        return self


def load_execution_approval(path: Path, *, expected_record_sha256: str,
                            manifest: DatasetManifest, code_revision: str,
                            split_config_id: str, source_file_sha256: str,
                            expected_source_rows: int,
                            feature_experiment_id: str = "baseline-v1",
                            feature_store_reuse_sha256: str | None = None,
                            quality_recovery_checkpoint_sha256: str | None = None,
                            ) -> ExecutionApproval:
    """Fail closed on an absent, altered or mismatched external approval record."""
    if (len(expected_record_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_record_sha256
    )):
        raise PermissionError("An independently supplied approval digest is required")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_record_sha256:
        raise PermissionError("Execution approval digest mismatch")
    record = ExecutionApproval.model_validate_json(raw)
    if (manifest.license_review != "APPROVED"
        or record.dataset_id != manifest.dataset_id
        or record.dataset_manifest_id != manifest.identity
        or record.code_revision != code_revision
        or record.split_config_id != split_config_id
        or record.source_file_sha256 != source_file_sha256
        or record.expected_source_rows != expected_source_rows):
        raise PermissionError("Dataset rights, revision, source or split not approved")
    if record.feature_experiment_id != feature_experiment_id:
        raise PermissionError("Feature experiment is not approved")
    if record.feature_store_reuse_sha256 != feature_store_reuse_sha256:
        raise PermissionError("Feature Store reuse is not approved")
    if (record.quality_recovery_checkpoint_sha256
        != quality_recovery_checkpoint_sha256):
        raise PermissionError("Quality recovery checkpoint is not approved")
    return record
