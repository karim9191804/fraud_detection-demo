"""Immutable, tenant-scoped transaction status observations (protocol 2)."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.contracts.transaction import CanonicalTransaction, normalize_utc
from fraudguard.contracts.transaction_v2 import BankingPostingV2


class LifecycleStatus(StrEnum):
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    POSTED = "POSTED"
    REJECTED = "REJECTED"
    REVERSED = "REVERSED"


class TransactionObservation(BaseModel):
    """A revision known only at its trusted effective availability time."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: Literal["2"] = "2"
    bank_namespace: str
    transaction_id: str
    revision_id: str
    transaction: CanonicalTransaction | BankingPostingV2
    event_time: datetime
    status: LifecycleStatus
    status_effective_at: datetime | None = None
    status_observed_at: datetime
    ingested_at: datetime
    available_at: datetime
    source_id: str
    source_snapshot: str
    status_provenance: str
    supersedes_revision_id: str | None = None

    @field_validator("event_time", "status_effective_at", "status_observed_at",
                     "ingested_at", "available_at")
    @classmethod
    def utc_time(cls, value: datetime | None) -> datetime | None:
        return normalize_utc(value) if value is not None else None

    @model_validator(mode="after")
    def check_observation(self) -> "TransactionObservation":
        if any(not item or item != item.strip() for item in (
            self.bank_namespace, self.transaction_id, self.revision_id, self.source_id,
            self.source_snapshot, self.status_provenance,
        )):
            raise ValueError("Observation identity and provenance are required")
        if self.supersedes_revision_id == self.revision_id:
            raise ValueError("Revision cannot supersede itself")
        if self.transaction.scoped_transaction_id != (self.bank_namespace, self.transaction_id):
            raise ValueError("Observation and transaction identity disagree")
        if self.transaction.event_time != self.event_time:
            raise ValueError("Observation and transaction event time disagree")
        if self.status_observed_at > self.ingested_at:
            raise ValueError("Status observation cannot follow trusted ingestion")
        if self.ingested_at < self.transaction.ingested_at:
            raise ValueError("Status ingestion cannot precede transaction ingestion")
        if self.available_at < max(self.ingested_at, self.transaction.effective_available_at):
            raise ValueError("Status cannot be available before trusted receipt")
        return self

    @property
    def scoped_revision_id(self) -> tuple[str, str, str]:
        return self.bank_namespace, self.transaction_id, self.revision_id
