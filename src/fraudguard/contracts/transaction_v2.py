"""Version 2 account posting contract; one economic transfer may have two postings."""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fraudguard.contracts.transaction import (
    CanonicalTransaction,
    Direction,
    TransactionType,
    normalize_utc,
    parse_exact_amount,
)


class TransferScope(StrEnum):
    INTERNAL = "INTERNAL"
    EXTERNAL = "EXTERNAL"
    UNKNOWN = "UNKNOWN"


class BankingPostingV2(BaseModel):
    """A signed balance impact on one tenant-scoped account, not an inferred transfer leg."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["2"] = "2"
    bank_namespace: str
    transaction_id: str
    transaction_type: TransactionType
    direction: Direction
    amount: Decimal
    currency: str
    impacted_account_token: str
    counterparty_account_token: str | None = None
    economic_transfer_id: str | None = None
    transfer_scope: TransferScope = TransferScope.UNKNOWN
    original_transaction_id: str | None = None
    source_event_id: str | None = None
    event_time: datetime
    ingested_at: datetime
    data_available_at: datetime | None = None

    @field_validator(
        "bank_namespace", "transaction_id", "impacted_account_token",
        "counterparty_account_token", "economic_transfer_id", "original_transaction_id",
        "source_event_id",
    )
    @classmethod
    def check_text(cls, value: str | None) -> str | None:
        if value is not None and (type(value) is not str or not value or value != value.strip()):
            raise ValueError("Expected nonblank identifier without outer spaces")
        return value

    @field_validator("amount", mode="before")
    @classmethod
    def check_amount(cls, value: object) -> Decimal:
        return parse_exact_amount(value)

    @field_validator("currency")
    @classmethod
    def check_currency(cls, value: str) -> str:
        if len(value) != 3 or not value.isascii() or not value.isalpha() or not value.isupper():
            raise ValueError("Expected three uppercase currency letters")
        return value

    @field_validator("event_time", "ingested_at", "data_available_at")
    @classmethod
    def check_time(cls, value: datetime | None) -> datetime | None:
        return normalize_utc(value) if value is not None else None

    @model_validator(mode="after")
    def check_semantics(self) -> "BankingPostingV2":
        if self.event_time > self.ingested_at:
            raise ValueError("Event cannot follow trusted ingestion")
        if self.data_available_at is not None and self.data_available_at < self.ingested_at:
            raise ValueError("Availability cannot precede ingestion")
        if (self.direction is Direction.DEBIT and self.amount >= 0
            or self.direction is Direction.CREDIT and self.amount <= 0):
            raise ValueError("Signed amount and posting direction disagree")
        if self.transaction_type in (TransactionType.REFUND, TransactionType.REVERSAL):
            if self.original_transaction_id is None:
                raise ValueError("Refund or reversal requires an original transaction reference")
        if self.original_transaction_id == self.transaction_id:
            raise ValueError("A posting cannot reference itself as original")
        if (self.transfer_scope is TransferScope.INTERNAL
            and self.counterparty_account_token is None):
            raise ValueError("Internal transfer requires a known counterparty account")
        if self.counterparty_account_token == self.impacted_account_token:
            raise ValueError("Impacted and counterparty account cannot be identical")
        if self.transaction_type is not TransactionType.TRANSFER and (
            self.transfer_scope is not TransferScope.UNKNOWN
            or self.economic_transfer_id is not None
        ):
            raise ValueError("Transfer scope and linkage require a transfer posting")
        return self

    @property
    def effective_available_at(self) -> datetime:
        return self.data_available_at or self.ingested_at

    @property
    def scoped_transaction_id(self) -> tuple[str, str]:
        return self.bank_namespace, self.transaction_id

    @property
    def scoped_impacted_account(self) -> tuple[str, str]:
        return self.bank_namespace, self.impacted_account_token


def migrate_v1_posting(transaction: CanonicalTransaction) -> BankingPostingV2:
    """Preserve the observed v1 account impact; never infer a matching leg or link."""
    return BankingPostingV2(
        bank_namespace=transaction.bank_namespace,
        transaction_id=transaction.transaction_id,
        transaction_type=transaction.transaction_type,
        direction=transaction.direction,
        amount=transaction.amount,
        currency=transaction.currency,
        impacted_account_token=transaction.source_account_token,
        counterparty_account_token=(
            transaction.destination_account_token
            if transaction.transaction_type is TransactionType.TRANSFER else None
        ),
        original_transaction_id=transaction.original_transaction_id,
        source_event_id=transaction.source_event_id,
        event_time=transaction.event_time,
        ingested_at=transaction.ingested_at,
        data_available_at=transaction.data_available_at,
    )


class EconomicTransferGroup(BaseModel):
    """Explicitly linked observations counted once as one economic transfer."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    bank_namespace: str
    economic_transfer_id: str | None
    postings: tuple[BankingPostingV2, ...]

    @model_validator(mode="after")
    def check_members(self) -> "EconomicTransferGroup":
        if not self.postings or any(
            item.bank_namespace != self.bank_namespace
            or item.economic_transfer_id != self.economic_transfer_id
            for item in self.postings
        ):
            raise ValueError("Economic group membership disagrees")
        if len({item.transaction_id for item in self.postings}) != len(self.postings):
            raise ValueError("Duplicate posting in economic group")
        if len(self.postings) > 2:
            raise ValueError("More than two postings in economic group")
        if len(self.postings) == 2:
            left, right = self.postings
            if (self.economic_transfer_id is None
                or left.transaction_type is not TransactionType.TRANSFER
                or right.transaction_type is not TransactionType.TRANSFER
                or left.direction is right.direction or left.currency != right.currency
                or left.amount != right.amount.copy_negate()
                or left.transfer_scope is not TransferScope.INTERNAL
                or right.transfer_scope is not TransferScope.INTERNAL
                or left.impacted_account_token != right.counterparty_account_token
                or right.impacted_account_token != left.counterparty_account_token):
                raise ValueError("Linked transfer legs disagree")
        return self


def group_economic_transfers(
    postings: tuple[BankingPostingV2, ...]
) -> tuple[EconomicTransferGroup, ...]:
    """Group only explicit linkage; an unlinked posting remains a singleton."""
    seen: dict[tuple[str, str], BankingPostingV2] = {}
    groups: dict[tuple[str, str], list[BankingPostingV2]] = {}
    for posting in postings:
        identity = posting.scoped_transaction_id
        if identity in seen:
            if seen[identity] != posting:
                raise ValueError("Conflicting posting identity")
            continue
        seen[identity] = posting
        key = (posting.bank_namespace, posting.economic_transfer_id
               if posting.economic_transfer_id is not None
               else f"unlinked:{posting.transaction_id}")
        # An explicit ID cannot be confused with the internal singleton key.
        if posting.economic_transfer_id is not None:
            key = (posting.bank_namespace, f"linked:{posting.economic_transfer_id}")
        groups.setdefault(key, []).append(posting)
    result = []
    for key, members in sorted(groups.items()):
        members.sort(key=lambda item: item.transaction_id)
        result.append(EconomicTransferGroup(
            bank_namespace=key[0], economic_transfer_id=members[0].economic_transfer_id,
            postings=tuple(members),
        ))
    return tuple(result)
