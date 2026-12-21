"""Versioned metadata and measured-file provenance for isolated public benchmarks."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    manifest_version: Literal["1"] = "1"
    dataset_id: str
    kaggle_ref: str
    kaggle_version: int
    original_source_url: str
    license_name: str
    license_review: Literal["PENDING", "APPROVED"] = "PENDING"
    access_status: Literal["METADATA_ONLY", "FILES_VERIFIED"] = "METADATA_ONLY"
    file_sha256: dict[str, str] = {}
    contract: Literal["RESTRICTED", "CANONICAL_V1", "BANKING_POSTING_V2", "NONE"]
    mapping_version: str
    mapping_config_id: str
    compatible_feature_set: str | None = None
    evaluation_protocol: str
    target_definition: str
    limitations: tuple[str, ...]

    @field_validator("dataset_id", "kaggle_ref", "original_source_url", "license_name",
                     "mapping_version", "evaluation_protocol", "target_definition")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value or value != value.strip():
            raise ValueError("Manifest metadata must be nonblank")
        return value

    @model_validator(mode="after")
    def validate_provenance(self) -> "DatasetManifest":
        if self.kaggle_version < 1 or "/" not in self.kaggle_ref:
            raise ValueError("A versioned Kaggle reference is required")
        hashes = (self.mapping_config_id, *self.file_sha256.values())
        if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
               for value in hashes):
            raise ValueError("Expected lowercase SHA-256 identity")
        if (self.access_status == "METADATA_ONLY") != (not self.file_sha256):
            raise ValueError("Measured file hashes are required only with verified files")
        if self.contract == "NONE" and self.compatible_feature_set is not None:
            raise ValueError("An unmapped dataset cannot claim feature compatibility")
        return self

    @property
    def identity(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Fingerprint exactly the local bytes, never a publisher-declared aggregate."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
