"""Declarative mapping configuration; transformations are a fixed allowlist."""

import re
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from fraudguard.contracts.transaction import (
    MAX_AMOUNT_CHARACTERS,
    MAX_AMOUNT_DIGITS,
    MAX_AMOUNT_FRACTIONAL_DIGITS,
    CanonicalTransaction,
    Direction,
    PaymentChannel,
    TransactionStatus,
    TransactionType,
)

Transform = Literal[
    "text",
    "decimal",
    "timestamp",
    "currency",
    "direction",
    "transaction_type",
    "payment_channel",
    "transaction_status",
]
SourceType = Literal["string", "decimal_string", "datetime_string"]
_TARGET_TRANSFORMS = {
    "transaction_id": "text",
    "source_event_id": "text",
    "correlation_id": "text",
    "source_account_token": "text",
    "destination_account_token": "text",
    "customer_token": "text",
    "beneficiary_token": "text",
    "account_type": "text",
    "payment_method": "text",
    "merchant_category": "text",
    "device_token": "text",
    "counterparty_country": "text",
    "original_transaction_id": "text",
    "amount": "decimal",
    "event_time": "timestamp",
    "currency": "currency",
    "direction": "direction",
    "transaction_type": "transaction_type",
    "payment_channel": "payment_channel",
    "transaction_status": "transaction_status",
}
_REQUIRED_TARGETS = {
    "transaction_id",
    "amount",
    "currency",
    "direction",
    "transaction_type",
    "event_time",
    "source_account_token",
}


class FieldMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: str
    target: str
    source_type: SourceType
    transform: Transform
    required: bool = True
    missing_policy: Literal["error", "omit"] = "error"

    @model_validator(mode="after")
    def check_rule(self) -> "FieldMapping":
        if not self.source.strip() or self.source != self.source.strip():
            raise PydanticCustomError("INVALID_MAPPING", "Source name must be non-blank")
        if self.target not in _TARGET_TRANSFORMS:
            raise PydanticCustomError("INVALID_MAPPING", "Target is not externally mappable")
        if self.transform != _TARGET_TRANSFORMS[self.target]:
            raise PydanticCustomError("INVALID_MAPPING", "Transformation incompatible with target")
        expected_type = {
            "decimal": "decimal_string",
            "timestamp": "datetime_string",
        }.get(self.transform, "string")
        if self.source_type != expected_type:
            raise PydanticCustomError("INVALID_MAPPING", "Source type incompatible with transform")
        if self.required and self.missing_policy == "omit":
            raise PydanticCustomError(
                "INVALID_MAPPING", "Required mapping cannot omit missing value"
            )
        if self.target in _REQUIRED_TARGETS and not self.required:
            raise PydanticCustomError(
                "INVALID_MAPPING", "Canonical required field must be mapped as required"
            )
        return self


class GenericAdapterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: str
    adapter_version: Literal["1"]
    bank_namespace: str
    mappings: tuple[FieldMapping, ...]
    timestamp_format: Literal["iso8601", "%Y-%m-%d %H:%M:%S"] = "iso8601"
    source_timezone: str | None = None
    allowed_currencies: tuple[str, ...]
    amount_max_characters: int = Field(
        default=MAX_AMOUNT_CHARACTERS, ge=1, le=MAX_AMOUNT_CHARACTERS, strict=True
    )
    amount_max_digits: int = Field(
        default=MAX_AMOUNT_DIGITS, ge=1, le=MAX_AMOUNT_DIGITS, strict=True
    )
    amount_max_fractional_digits: int = Field(
        default=MAX_AMOUNT_FRACTIONAL_DIGITS, ge=0, le=MAX_AMOUNT_FRACTIONAL_DIGITS, strict=True
    )
    currency_map: dict[str, str] = Field(default_factory=dict)
    transaction_type_map: dict[str, TransactionType]
    direction_map: dict[str, Direction]
    channel_map: dict[str, PaymentChannel] = Field(default_factory=dict)
    status_map: dict[str, TransactionStatus] = Field(default_factory=dict)

    @field_validator("source_timezone")
    @classmethod
    def check_timezone(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError):
                raise PydanticCustomError("INVALID_TIMEZONE", "Unknown IANA timezone") from None
        return value

    @model_validator(mode="after")
    def check_config(self) -> "GenericAdapterConfig":
        if (
            not self.schema_id.strip()
            or self.schema_id != self.schema_id.strip()
            or not self.bank_namespace.strip()
            or self.bank_namespace != self.bank_namespace.strip()
        ):
            raise PydanticCustomError("INVALID_MAPPING", "Schema and namespace must be non-blank")
        sources = [rule.source for rule in self.mappings]
        targets = [rule.target for rule in self.mappings]
        if len(sources) != len(set(sources)) or len(targets) != len(set(targets)):
            raise PydanticCustomError("AMBIGUOUS_MAPPING", "Duplicate source or target mapping")
        if not _REQUIRED_TARGETS.issubset(targets):
            raise PydanticCustomError("INVALID_MAPPING", "Required canonical mappings are missing")
        if not self.allowed_currencies or any(
            type(code) is not str or not re.fullmatch(r"[A-Z]{3}", code)
            for code in self.allowed_currencies
        ):
            raise PydanticCustomError("INVALID_MAPPING", "Invalid allowed currency list")
        if any(code not in self.allowed_currencies for code in self.currency_map.values()):
            raise PydanticCustomError("INVALID_MAPPING", "Currency alias maps outside allowed list")
        if not self.transaction_type_map or not self.direction_map:
            raise PydanticCustomError("INVALID_MAPPING", "Transaction and direction maps required")
        if not set(_TARGET_TRANSFORMS).issubset(CanonicalTransaction.model_fields):
            raise PydanticCustomError("INVALID_MAPPING", "Target field does not exist")
        return self
