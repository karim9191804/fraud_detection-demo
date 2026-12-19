"""Bank-neutral raw transaction contract, version 1. No labels or model outputs."""

import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticCustomError

TRANSACTION_SCHEMA_VERSION = "1"
_DECIMAL = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_CURRENCY = re.compile(r"[A-Z]{3}\Z")
_COUNTRY = re.compile(r"[A-Z]{2}\Z")
_OFFSET = re.compile(r"[+-](?:0[0-9]|1[0-3]):[0-5][0-9]\Z|[+-]14:00\Z")
_ISO_EVENT_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|(?P<offset>[+-][0-9]{2}:[0-9]{2}))?\Z"
)
MAX_AMOUNT_CHARACTERS = 64
MAX_AMOUNT_DIGITS = 36
MAX_AMOUNT_FRACTIONAL_DIGITS = 12


def parse_exact_amount(
    value: object,
    *,
    max_characters: int = MAX_AMOUNT_CHARACTERS,
    max_digits: int = MAX_AMOUNT_DIGITS,
    max_fractional_digits: int = MAX_AMOUNT_FRACTIONAL_DIGITS,
) -> Decimal:
    """Parse plain decimal text or an internal Decimal without rounding."""
    if type(value) is str:
        if len(value) > max_characters or not _DECIMAL.fullmatch(value):
            raise PydanticCustomError("INVALID_AMOUNT", "Unsupported decimal representation")
        decimal_value = Decimal(value)
    elif type(value) is Decimal:
        decimal_value = value
    else:
        raise PydanticCustomError("INVALID_AMOUNT", "Expected exact decimal amount")
    if not decimal_value.is_finite() or decimal_value == 0:
        raise PydanticCustomError("INVALID_AMOUNT", "Amount must be finite and non-zero")
    parts = decimal_value.as_tuple()
    integer_digits = max(1, len(parts.digits) + parts.exponent)
    fractional_digits = max(0, -parts.exponent)
    if integer_digits + fractional_digits > max_digits or fractional_digits > max_fractional_digits:
        raise PydanticCustomError("INVALID_AMOUNT", "Amount exceeds configured precision")
    return decimal_value


def parse_complete_iso_timestamp(value: str) -> datetime:
    """Require full seconds and an ISO date-time; offset may be supplied by an adapter zone."""
    match = _ISO_EVENT_TIME.fullmatch(value)
    if match is None or (match.group("offset") and not _OFFSET.fullmatch(match.group("offset"))):
        raise PydanticCustomError("INVALID_TIMESTAMP", "Invalid complete ISO timestamp or offset")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None and abs(parsed.utcoffset()) > timedelta(hours=14):
            raise ValueError
    except (ValueError, OverflowError):
        raise PydanticCustomError("INVALID_TIMESTAMP", "Invalid timestamp or UTC offset") from None
    return parsed


def normalize_utc(value: datetime) -> datetime:
    try:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        if abs(value.utcoffset()) > timedelta(hours=14):
            raise ValueError
        return value.astimezone(UTC)
    except (ValueError, OverflowError, OSError):
        raise PydanticCustomError(
            "INVALID_TIMESTAMP", "Cannot normalize timestamp to UTC"
        ) from None


class TransactionType(StrEnum):
    TRANSFER = "TRANSFER"
    CARD_PAYMENT = "CARD_PAYMENT"
    WITHDRAWAL = "WITHDRAWAL"
    DEPOSIT = "DEPOSIT"
    REFUND = "REFUND"
    REVERSAL = "REVERSAL"


class Direction(StrEnum):
    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class PaymentChannel(StrEnum):
    WEB = "WEB"
    MOBILE = "MOBILE"
    ATM = "ATM"
    BRANCH = "BRANCH"
    API = "API"
    UNKNOWN = "UNKNOWN"


class TransactionStatus(StrEnum):
    PENDING = "PENDING"
    POSTED = "POSTED"
    REVERSED = "REVERSED"
    UNKNOWN = "UNKNOWN"


class CanonicalTransaction(BaseModel):
    """Signed amount describes the balance impact on source_account_token."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True)

    schema_version: str
    bank_namespace: str
    transaction_id: str
    amount: Decimal
    currency: str
    direction: Direction
    transaction_type: TransactionType
    event_time: datetime
    ingested_at: datetime
    source_account_token: str

    source_event_id: str | None = None
    correlation_id: str | None = None
    data_available_at: datetime | None = None
    source_timezone: str | None = None
    destination_account_token: str | None = None
    customer_token: str | None = None
    beneficiary_token: str | None = None
    account_type: str | None = None
    payment_channel: PaymentChannel | None = None
    payment_method: str | None = None
    merchant_category: str | None = None
    counterparty_country: str | None = None
    device_token: str | None = None
    transaction_status: TransactionStatus | None = None
    original_transaction_id: str | None = None

    @field_validator("schema_version", mode="before")
    @classmethod
    def check_version(cls, value: object) -> str:
        if type(value) is not str or value != TRANSACTION_SCHEMA_VERSION:
            raise PydanticCustomError(
                "UNSUPPORTED_CONTRACT_VERSION", "Unsupported contract version"
            )
        return value

    @field_validator(
        "bank_namespace",
        "transaction_id",
        "source_account_token",
        "source_event_id",
        "correlation_id",
        "destination_account_token",
        "customer_token",
        "beneficiary_token",
        "account_type",
        "payment_method",
        "merchant_category",
        "device_token",
        "original_transaction_id",
        mode="before",
    )
    @classmethod
    def check_identifier_or_text(cls, value: object) -> str | None:
        if value is None:
            return None
        if type(value) is not str or not value.strip() or value != value.strip():
            raise PydanticCustomError(
                "INVALID_TEXT", "Expected non-blank text without outer spaces"
            )
        return value

    @field_validator("amount", mode="before")
    @classmethod
    def check_amount(cls, value: object) -> Decimal:
        return parse_exact_amount(value)

    @field_validator("currency", mode="before")
    @classmethod
    def check_currency(cls, value: object) -> str:
        if type(value) is not str or not _CURRENCY.fullmatch(value):
            raise PydanticCustomError(
                "INVALID_CURRENCY", "Expected three uppercase currency letters"
            )
        return value

    @field_validator("counterparty_country", mode="before")
    @classmethod
    def check_country(cls, value: object) -> str | None:
        if value is not None and (type(value) is not str or not _COUNTRY.fullmatch(value)):
            raise PydanticCustomError("INVALID_COUNTRY", "Expected two uppercase country letters")
        return value

    @field_validator("event_time", "ingested_at", "data_available_at", mode="before")
    @classmethod
    def check_timestamp(cls, value: object) -> datetime | None:
        if value is None:
            return None
        if type(value) is str:
            value = parse_complete_iso_timestamp(value)
        if type(value) is not datetime:
            raise PydanticCustomError("INVALID_TIMESTAMP", "Timezone-aware timestamp required")
        return normalize_utc(value)

    @field_validator("source_timezone", mode="before")
    @classmethod
    def check_source_timezone(cls, value: object) -> str | None:
        if value is None:
            return None
        if type(value) is not str or not value:
            raise PydanticCustomError("INVALID_TIMEZONE", "Invalid source timezone")
        if not _OFFSET.fullmatch(value):
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError):
                raise PydanticCustomError("INVALID_TIMEZONE", "Invalid source timezone") from None
        return value

    @model_validator(mode="after")
    def check_semantics(self) -> "CanonicalTransaction":
        if self.event_time > self.ingested_at:
            raise PydanticCustomError("FUTURE_EVENT_TIME", "Future events are unsupported in v1")
        if self.transaction_type is TransactionType.TRANSFER and not self.destination_account_token:
            raise PydanticCustomError(
                "MISSING_DESTINATION", "Transfer requires destination account"
            )
        if self.transaction_type in {TransactionType.REFUND, TransactionType.REVERSAL}:
            if not self.original_transaction_id:
                raise PydanticCustomError(
                    "MISSING_ORIGINAL_TRANSACTION", "Original transaction required"
                )
        if self.direction is Direction.DEBIT and self.amount >= 0:
            raise PydanticCustomError("DIRECTION_MISMATCH", "Debit amount must be negative")
        if self.direction is Direction.CREDIT and self.amount <= 0:
            raise PydanticCustomError("DIRECTION_MISMATCH", "Credit amount must be positive")
        expected = {
            TransactionType.TRANSFER: Direction.DEBIT,
            TransactionType.CARD_PAYMENT: Direction.DEBIT,
            TransactionType.WITHDRAWAL: Direction.DEBIT,
            TransactionType.DEPOSIT: Direction.CREDIT,
            TransactionType.REFUND: Direction.CREDIT,
        }
        if (
            self.transaction_type in expected
            and self.direction is not expected[self.transaction_type]
        ):
            raise PydanticCustomError(
                "DIRECTION_MISMATCH", "Direction incompatible with transaction type"
            )
        if self.data_available_at is not None and self.data_available_at < self.ingested_at:
            raise PydanticCustomError(
                "INVALID_AVAILABILITY_TIME", "Availability precedes ingestion"
            )
        return self

    @property
    def effective_available_at(self) -> datetime:
        """Earliest trusted platform time at which this record can be used."""
        return self.data_available_at or self.ingested_at

    @property
    def scoped_transaction_id(self) -> tuple[str, str]:
        return self.bank_namespace, self.transaction_id

    @property
    def scoped_source_account(self) -> tuple[str, str]:
        return self.bank_namespace, self.source_account_token
