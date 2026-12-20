"""Explicit reference relationship between observation sources and certified feeds."""

import hashlib
import json
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.contracts.transaction import normalize_utc


class SourceFeedBinding(BaseModel):
    """Synthetic-only reference evidence; not a bank-approved source contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: Literal["1"] = "1"
    bank_namespace: str
    source_feed: str
    observation_source_ids: tuple[str, ...]
    coverage_source_ids: tuple[str, ...]
    revision_id: str
    available_at: datetime
    provenance: str
    status: Literal["SYNTHETIC_VERIFIED", "UNVERIFIED"]

    @field_validator("available_at")
    @classmethod
    def utc_time(cls, value: datetime) -> datetime:
        return normalize_utc(value)

    @model_validator(mode="after")
    def check_binding(self) -> "SourceFeedBinding":
        text = (self.bank_namespace, self.source_feed, self.revision_id, self.provenance,
                *self.observation_source_ids, *self.coverage_source_ids)
        if (any(not value or value != value.strip() for value in text)
            or not self.observation_source_ids or not self.coverage_source_ids
            or len(set(self.observation_source_ids)) != len(self.observation_source_ids)
            or len(set(self.coverage_source_ids)) != len(self.coverage_source_ids)):
            raise ValueError("Source binding needs explicit unique source IDs and provenance")
        return self

    @property
    def identity(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
