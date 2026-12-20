"""Source-certified, immutable historical coverage assertions (protocol 2)."""

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.contracts.transaction import TransactionType, normalize_utc
from fraudguard.feature_store.base import CoverageInterval


class EntityScope(StrEnum):
    ACCOUNT = "ACCOUNT"
    CUSTOMER = "CUSTOMER"


class CoverageClaim(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    INCOMPLETE = "INCOMPLETE"
    UNKNOWN = "UNKNOWN"


class Certification(StrEnum):
    CERTIFIED = "CERTIFIED"
    UNCERTIFIED = "UNCERTIFIED"
    RETRACTED = "RETRACTED"


class CoverageAssertion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: Literal["2"] = "2"
    bank_namespace: str
    entity_scope: EntityScope
    entity_token: str
    event_types: tuple[TransactionType, ...]
    source_feed: str
    source_id: str
    source_snapshot: str
    revision_id: str
    supersedes_revision_id: str | None = None
    start: datetime
    end: datetime
    observed_at: datetime
    ingested_at: datetime
    available_at: datetime
    claim: CoverageClaim
    certification: Certification
    watermark: datetime | None = None

    @field_validator("start", "end", "observed_at", "ingested_at", "available_at",
                     "watermark")
    @classmethod
    def utc_time(cls, value: datetime | None) -> datetime | None:
        return normalize_utc(value) if value is not None else None

    @model_validator(mode="after")
    def check_assertion(self) -> "CoverageAssertion":
        if any(not item or item != item.strip() for item in (
            self.bank_namespace, self.entity_token, self.source_feed, self.source_id,
            self.source_snapshot, self.revision_id,
        )):
            raise ValueError("Coverage scope and source provenance are required")
        if (not self.start < self.end or self.observed_at > self.ingested_at
            or self.ingested_at > self.available_at):
            raise ValueError("Invalid coverage interval or observation chronology")
        if len(set(self.event_types)) != len(self.event_types) or not self.event_types:
            raise ValueError("Coverage event types must be explicit and unique")
        if self.supersedes_revision_id == self.revision_id:
            raise ValueError("Coverage revision cannot supersede itself")
        if self.claim is CoverageClaim.COMPLETE and self.certification is Certification.CERTIFIED:
            if (self.observed_at < self.end or self.watermark is None
                or self.watermark < self.end or self.watermark > self.observed_at):
                raise ValueError("Complete certification needs an end-of-window watermark")
        return self

    @property
    def scoped_revision_id(self) -> tuple[str, str, str, str, str]:
        return (self.bank_namespace, self.entity_scope.value, self.entity_token,
                self.source_feed, self.revision_id)


class CoverageResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    state: Literal[
        "CERTIFIED_COMPLETE", "CERTIFIED_EMPTY", "PARTIAL", "MISSING",
        "UNCERTIFIED", "CONFLICTING"
    ]
    assertion_revisions: tuple[str, ...]


class CoverageHistoryStore:
    observation_protocol_version = "2"

    def __init__(self) -> None:
        self._assertions: dict[tuple[str, str, str, str, str], CoverageAssertion] = {}

    def ingest(self, assertion: CoverageAssertion) -> bool:
        key = assertion.scoped_revision_id
        previous = self._assertions.get(key)
        if previous is not None:
            if previous != assertion:
                raise ValueError("Conflicting coverage revision")
            return False
        for item in self._assertions.values():
            if (self._source_key(item) == self._source_key(assertion)
                and item.available_at == assertion.available_at
                and item.claim != assertion.claim):
                raise ValueError("Ambiguous equal-time coverage revisions")
        self._assertions[key] = assertion
        return True

    @staticmethod
    def _source_key(item: CoverageAssertion) -> tuple:
        return (item.bank_namespace, item.entity_scope, item.entity_token,
                item.source_feed, item.source_id, item.start, item.end,
                frozenset(item.event_types))

    def _active_as_of(self, cutoff: datetime) -> tuple[CoverageAssertion, ...]:
        when = normalize_utc(cutoff)
        latest: dict[tuple, CoverageAssertion] = {}
        for item in self._assertions.values():
            if item.available_at > when:
                continue
            key = self._source_key(item)
            previous = latest.get(key)
            if previous is None or (item.available_at, item.revision_id) > (
                previous.available_at, previous.revision_id
            ):
                latest[key] = item
        return tuple(latest.values())

    def _relevant(
        self, bank_namespace: str, scope: EntityScope, token: str, feed: str,
        event_types: frozenset[TransactionType], start: datetime, end: datetime,
        cutoff: datetime, source_ids: frozenset[str] | None = None,
    ) -> tuple[CoverageAssertion, ...]:
        return tuple(sorted((item for item in self._active_as_of(cutoff)
            if item.bank_namespace == bank_namespace and item.entity_scope is scope
            and item.entity_token == token and item.source_feed == feed
            and (source_ids is None or item.source_id in source_ids)
            and not event_types.isdisjoint(item.event_types)
            and item.start < end and item.end > start
            ), key=lambda item: (
            item.start, item.end, item.available_at, item.revision_id
        )))

    def resolve_as_of(
        self, bank_namespace: str, scope: EntityScope, token: str, feed: str,
        event_types: tuple[TransactionType, ...], start: datetime, end: datetime,
        cutoff: datetime, observed_count: int | None = None,
        source_ids: tuple[str, ...] | None = None,
    ) -> CoverageResolution:
        begin, finish = normalize_utc(start), normalize_utc(end)
        if (begin >= finish or not event_types
            or len(set(event_types)) != len(event_types)
            or observed_count is not None and observed_count < 0
            or source_ids is not None and (
                not source_ids or len(set(source_ids)) != len(source_ids)
            )):
            raise ValueError("Invalid coverage query")
        relevant = self._relevant(bank_namespace, scope, token, feed,
                                  frozenset(event_types), begin, finish, cutoff,
                                  frozenset(source_ids) if source_ids is not None else None)
        revisions = tuple(item.revision_id for item in relevant)
        if not relevant:
            return CoverageResolution(state="MISSING", assertion_revisions=())
        certified = tuple(item for item in relevant
                          if item.certification is Certification.CERTIFIED)
        complete = tuple(item for item in certified
                         if item.claim is CoverageClaim.COMPLETE
                         and set(event_types).issubset(item.event_types))
        contradictory = tuple(item for item in certified
                              if item.claim in (CoverageClaim.INCOMPLETE, CoverageClaim.PARTIAL))
        if any(left.start < right.end and right.start < left.end
               for left in complete for right in contradictory):
            return CoverageResolution(state="CONFLICTING", assertion_revisions=revisions)
        cursor = begin
        for item in complete:
            if item.start > cursor:
                break
            cursor = max(cursor, item.end)
        if cursor >= finish:
            state = "CERTIFIED_EMPTY" if observed_count == 0 else "CERTIFIED_COMPLETE"
        elif certified:
            state = "PARTIAL"
        else:
            state = "UNCERTIFIED"
        return CoverageResolution(state=state, assertion_revisions=revisions)

    def evidence_identity_as_of(
        self, bank_namespace: str, scope: EntityScope, token: str, feed: str,
        event_types: tuple[TransactionType, ...], start: datetime, end: datetime,
        cutoff: datetime, *, source_ids: tuple[str, ...],
    ) -> str:
        """Fingerprint only bound assertions visible by this decision cutoff."""
        relevant = self._relevant(
            bank_namespace, scope, token, feed, frozenset(event_types),
            normalize_utc(start), normalize_utc(end), cutoff, frozenset(source_ids),
        )
        payload = [item.model_dump(mode="json") for item in relevant]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def complete_intervals_as_of(
        self, bank_namespace: str, account_token: str, feed: str, cutoff: datetime
    ) -> tuple[CoverageInterval, ...]:
        """Only uncontradicted certified full-feed assertions can justify v1 history."""
        items = tuple(item for item in self._active_as_of(cutoff)
            if item.bank_namespace == bank_namespace and item.entity_scope is EntityScope.ACCOUNT
            and item.entity_token == account_token and item.source_feed == feed
            and item.certification is Certification.CERTIFIED)
        complete = tuple(item for item in items if item.claim is CoverageClaim.COMPLETE
                         and set(item.event_types) == set(TransactionType))
        negative = tuple(item for item in items if item.claim in (
            CoverageClaim.INCOMPLETE, CoverageClaim.PARTIAL
        ))
        return tuple(CoverageInterval(
            bank_namespace, account_token, item.start, item.end, item.available_at
        ) for item in sorted(complete, key=lambda value: (
            value.start, value.end, value.revision_id
        )) if not any(item.start < other.end and other.start < item.end
                     and not set(item.event_types).isdisjoint(other.event_types)
                     for other in negative))

    @property
    def identity(self) -> str:
        payload = [item.model_dump(mode="json") for _, item in sorted(self._assertions.items())]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
