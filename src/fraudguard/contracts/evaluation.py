"""Evaluation-only outcomes and samples; raw transactions never contain labels."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fraudguard.contracts.feature import FeatureResult
from fraudguard.contracts.transaction import CanonicalTransaction, normalize_utc
from fraudguard.contracts.transaction_v2 import BankingPostingV2
from fraudguard.features.banking_v2 import BankingFeatureResult


class LabelState(StrEnum):
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"


class EvaluationLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["1"] = "1"
    bank_namespace: str
    transaction_id: str
    target_definition: str
    state: LabelState
    value: bool | None = None
    state_observed_at: datetime
    available_at: datetime | None = None
    outcome_window_seconds: int | None = Field(default=None, gt=0)
    dataset_provenance: str

    @field_validator("state_observed_at", "available_at")
    @classmethod
    def utc_time(cls, value: datetime | None) -> datetime | None:
        return normalize_utc(value) if value is not None else None

    @model_validator(mode="after")
    def check_state(self) -> "EvaluationLabel":
        if any(not text or text != text.strip() for text in (
            self.bank_namespace, self.transaction_id, self.target_definition,
            self.dataset_provenance,
        )):
            raise ValueError("Label identity, target, and provenance are required")
        if self.state is LabelState.CONFIRMED:
            if type(self.value) is not bool or self.available_at is None:
                raise ValueError("Confirmed label needs a boolean value and availability time")
            if self.available_at < self.state_observed_at:
                raise ValueError("Label cannot be available before confirmation is observed")
        elif self.value is not None or self.available_at is not None:
            raise ValueError("Unknown or pending labels cannot carry an outcome value")
        return self

    def usable_at(self, cutoff: datetime) -> bool:
        return self.state is LabelState.CONFIRMED and self.available_at <= normalize_utc(cutoff)


@dataclass(frozen=True)
class EvaluationSample:
    transaction: CanonicalTransaction | BankingPostingV2
    features: FeatureResult
    label: EvaluationLabel | None = None

    def __post_init__(self) -> None:
        tx = self.transaction
        result = self.features
        if not isinstance(tx, CanonicalTransaction | BankingPostingV2):
            raise ValueError("Unsupported evaluation transaction contract")
        if isinstance(tx, BankingPostingV2) != isinstance(result, BankingFeatureResult):
            raise ValueError("Posting evaluation requires a banking feature result")
        if (tx.bank_namespace, tx.transaction_id) != (
            result.bank_namespace, result.transaction_id
        ):
            raise ValueError("Feature and transaction identity mismatch")
        if result.decision_cutoff < tx.effective_available_at:
            raise ValueError("Features precede target availability")
        if self.label is not None:
            if (tx.bank_namespace, tx.transaction_id) != (
                self.label.bank_namespace, self.label.transaction_id
            ):
                raise ValueError("Cross-tenant or mismatched label")
            if self.label.state_observed_at < tx.event_time:
                raise ValueError("Label state cannot precede its transaction")
        for item in result.features:
            coverage = item.coverage
            if coverage is not None and (
                coverage.window_end > tx.event_time
                or coverage.known_at is not None and coverage.known_at > result.decision_cutoff
            ):
                raise ValueError("Future historical coverage in feature result")

    @property
    def scoped_id(self) -> tuple[str, str]:
        return self.transaction.scoped_transaction_id
