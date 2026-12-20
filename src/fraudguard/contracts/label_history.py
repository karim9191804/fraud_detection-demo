"""Immutable fraud/AML target observations, separate from raw transactions."""

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.contracts.evaluation import EvaluationLabel, LabelState
from fraudguard.contracts.transaction import normalize_utc


class OutcomeState(StrEnum):
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    CONFIRMED_LEGITIMATE = "CONFIRMED_LEGITIMATE"
    CONFIRMED_FRAUD = "CONFIRMED_FRAUD"
    CONFIRMED_NEGATIVE = "CONFIRMED_NEGATIVE"
    CONFIRMED_POSITIVE = "CONFIRMED_POSITIVE"
    RETRACTED = "RETRACTED"
    REOPENED = "REOPENED"


class LabelObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol_version: Literal["2"] = "2"
    bank_namespace: str
    transaction_id: str
    target_definition: str
    revision_id: str
    state: OutcomeState
    observed_at: datetime
    ingested_at: datetime
    available_at: datetime
    source_id: str
    source_snapshot: str
    dataset_provenance: str
    supersedes_revision_id: str | None = None

    @field_validator("observed_at", "ingested_at", "available_at")
    @classmethod
    def utc_time(cls, value: datetime) -> datetime:
        return normalize_utc(value)

    @model_validator(mode="after")
    def check_observation(self) -> "LabelObservation":
        if any(not item or item != item.strip() for item in (
            self.bank_namespace, self.transaction_id, self.target_definition,
            self.revision_id, self.source_id, self.source_snapshot, self.dataset_provenance,
        )):
            raise ValueError("Label identity, target and provenance are required")
        if self.supersedes_revision_id == self.revision_id:
            raise ValueError("Label revision cannot supersede itself")
        if self.observed_at > self.ingested_at or self.ingested_at > self.available_at:
            raise ValueError("Label observation, ingestion and availability must be ordered")
        return self

    @property
    def scoped_revision_id(self) -> tuple[str, str, str, str]:
        return (self.bank_namespace, self.transaction_id,
                self.target_definition, self.revision_id)


class LabelHistoryStore:
    observation_protocol_version = "2"

    def __init__(self) -> None:
        self._revisions: dict[tuple[str, str, str, str], LabelObservation] = {}
        self._by_target: dict[tuple[str, str, str], list[LabelObservation]] = {}

    def ingest(self, observation: LabelObservation) -> bool:
        key = observation.scoped_revision_id
        previous = self._revisions.get(key)
        if previous is not None:
            if previous != observation:
                raise ValueError("Conflicting label revision")
            return False
        logical = key[:3]
        existing = self._by_target.get(logical, ())
        if existing and any(item.dataset_provenance != observation.dataset_provenance
                            for item in existing):
            raise ValueError("Conflicting label source provenance")
        if any(item.available_at == observation.available_at
               and item.observed_at == observation.observed_at
               and item.state != observation.state for item in existing):
            raise ValueError("Ambiguous equal-time label revisions")
        self._revisions[key] = observation
        self._by_target.setdefault(logical, []).append(observation)
        return True

    def resolve_as_of(
        self, bank_namespace: str, transaction_id: str, target_definition: str,
        cutoff: datetime,
    ) -> LabelObservation | None:
        when = normalize_utc(cutoff)
        candidates = [item for item in self._by_target.get((
            bank_namespace, transaction_id, target_definition
        ), ()) if item.available_at <= when]
        return max(candidates, key=lambda item: (
            item.available_at, item.observed_at, item.revision_id
        )) if candidates else None

    def evaluation_label_as_of(
        self, bank_namespace: str, transaction_id: str, target_definition: str,
        cutoff: datetime,
    ) -> EvaluationLabel | None:
        item = self.resolve_as_of(bank_namespace, transaction_id, target_definition, cutoff)
        if item is None:
            return None
        confirmed = item.state in (
            OutcomeState.CONFIRMED_LEGITIMATE, OutcomeState.CONFIRMED_FRAUD,
            OutcomeState.CONFIRMED_NEGATIVE, OutcomeState.CONFIRMED_POSITIVE,
        )
        state = (LabelState.CONFIRMED if confirmed else
                 LabelState.PENDING if item.state in (OutcomeState.PENDING, OutcomeState.REOPENED)
                 else LabelState.UNKNOWN)
        return EvaluationLabel(
            bank_namespace=item.bank_namespace, transaction_id=item.transaction_id,
            target_definition=item.target_definition, state=state,
            value=(item.state in (OutcomeState.CONFIRMED_FRAUD,
                                  OutcomeState.CONFIRMED_POSITIVE)) if confirmed else None,
            state_observed_at=item.observed_at,
            available_at=item.available_at if confirmed else None,
            dataset_provenance=item.dataset_provenance,
        )

    @property
    def identity(self) -> str:
        payload = [item.model_dump(mode="json") for _, item in sorted(self._revisions.items())]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
