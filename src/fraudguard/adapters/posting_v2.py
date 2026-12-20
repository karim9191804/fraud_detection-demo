"""Configured, bank-neutral schema-2 posting adapter for synthetic reference feeds."""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from fraudguard.adapters.generic import _parse_timestamp
from fraudguard.contracts.data_quality import DataQualityIssue
from fraudguard.contracts.lifecycle import LifecycleStatus
from fraudguard.contracts.transaction import (
    Direction,
    TransactionType,
    normalize_utc,
    parse_exact_amount,
)
from fraudguard.contracts.transaction_v2 import BankingPostingV2, TransferScope

_TARGET_TRANSFORMS = {
    "transaction_id": "text", "source_event_id": "text",
    "impacted_account_token": "text", "counterparty_account_token": "text",
    "economic_transfer_id": "text", "original_transaction_id": "text",
    "amount": "decimal", "currency": "currency", "event_time": "timestamp",
    "data_available_at": "timestamp", "transaction_type": "transaction_type",
    "direction": "direction", "transfer_scope": "transfer_scope",
    "lifecycle_status": "lifecycle_status",
}
_REQUIRED = {
    "transaction_id", "impacted_account_token", "amount", "currency",
    "event_time", "transaction_type", "direction",
}


class PostingFieldMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source: str
    target: str
    source_type: Literal["string", "decimal_string", "datetime_string"]
    transform: Literal[
        "text", "decimal", "timestamp", "currency", "transaction_type",
        "direction", "transfer_scope", "lifecycle_status",
    ]
    required: bool = True
    missing_policy: Literal["error", "omit"] = "error"

    @model_validator(mode="after")
    def validate_mapping(self) -> "PostingFieldMapping":
        if not self.source or self.source != self.source.strip():
            raise ValueError("Nonblank source field required")
        if _TARGET_TRANSFORMS.get(self.target) != self.transform:
            raise ValueError("Unsupported target or transform")
        expected = {"decimal": "decimal_string", "timestamp": "datetime_string"}.get(
            self.transform, "string"
        )
        if self.source_type != expected or (self.required and self.missing_policy == "omit"):
            raise ValueError("Incompatible source type or missing policy")
        if self.target in _REQUIRED and not self.required:
            raise ValueError("Required posting target cannot be optional")
        return self


class PostingAdapterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: str
    adapter_version: Literal["1"]
    bank_namespace: str
    mappings: tuple[PostingFieldMapping, ...]
    timestamp_format: Literal["iso8601", "%Y-%m-%d %H:%M:%S"] = "iso8601"
    source_timezone: str | None = None
    allowed_currencies: tuple[str, ...]
    currency_map: dict[str, str] = Field(default_factory=dict)
    transaction_type_map: dict[str, TransactionType]
    direction_map: dict[str, Direction]
    transfer_scope_map: dict[str, TransferScope] = Field(default_factory=dict)
    lifecycle_status_map: dict[str, LifecycleStatus] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_config(self) -> "PostingAdapterConfig":
        for value in (self.schema_id, self.bank_namespace):
            if type(value) is not str or not value or value != value.strip():
                raise ValueError("Schema and tenant namespace are required")
        sources = [rule.source for rule in self.mappings]
        targets = [rule.target for rule in self.mappings]
        if (len(sources) != len(set(sources)) or len(targets) != len(set(targets))
            or not _REQUIRED.issubset(targets)):
            raise ValueError("Duplicate or missing required mapping")
        if (not self.allowed_currencies
            or len(set(self.allowed_currencies)) != len(self.allowed_currencies)
            or any(type(code) is not str or not re.fullmatch(r"[A-Z]{3}", code)
                   for code in self.allowed_currencies)
            or any(code not in self.allowed_currencies for code in self.currency_map.values())):
            raise ValueError("Invalid currency allowlist or alias")
        if not self.transaction_type_map or not self.direction_map:
            raise ValueError("Transaction type and direction maps required")
        for mapping in (
            self.currency_map, self.transaction_type_map, self.direction_map,
            self.transfer_scope_map, self.lifecycle_status_map,
        ):
            if any(type(key) is not str or not key or key != key.strip() for key in mapping):
                raise ValueError("Source map keys must be nonblank")
        if (("transfer_scope" in targets and not self.transfer_scope_map)
            or ("lifecycle_status" in targets and not self.lifecycle_status_map)):
            raise ValueError("Mapped scope or status requires an explicit value map")
        if self.source_timezone is not None:
            try:
                ZoneInfo(self.source_timezone)
            except (ZoneInfoNotFoundError, ValueError, TypeError):
                raise ValueError("Invalid IANA source timezone") from None
        return self

    @property
    def identity(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PostingAdaptationResult:
    posting: BankingPostingV2 | None
    lifecycle_status: LifecycleStatus | None
    issues: tuple[DataQualityIssue, ...]

    @property
    def valid(self) -> bool:
        return self.posting is not None and not any(i.severity == "ERROR" for i in self.issues)


class GenericPostingAdapter:
    """No bank mapping is installed implicitly; the caller supplies a validated profile."""

    def __init__(self, config: PostingAdapterConfig, *,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._config = config.model_copy(deep=True)
        self.config_id = config.identity
        self._clock = clock

    @property
    def config(self) -> PostingAdapterConfig:
        return self._config.model_copy(deep=True)

    def adapt(self, payload: Mapping[str, object], *, schema_id: str) -> PostingAdaptationResult:
        if schema_id != self._config.schema_id:
            return PostingAdaptationResult(
                None, None, (DataQualityIssue("UNSUPPORTED_SOURCE_SCHEMA"),)
            )
        if not isinstance(payload, Mapping):
            return PostingAdaptationResult(None, None, (DataQualityIssue("INVALID_PAYLOAD"),))
        expected = {rule.source for rule in self._config.mappings}
        if set(payload) - expected:
            return PostingAdaptationResult(None, None, (DataQualityIssue("UNMAPPED_SOURCE_FIELD"),))
        try:
            trusted_time = normalize_utc(self._clock())
        except (PydanticCustomError, AttributeError, TypeError):
            return PostingAdaptationResult(None, None, (DataQualityIssue("INVALID_TRUSTED_CLOCK"),))
        values: dict[str, object] = {
            "schema_version": "2", "bank_namespace": self._config.bank_namespace,
            "ingested_at": trusted_time,
        }
        issues: list[DataQualityIssue] = []
        for rule in self._config.mappings:
            if rule.source not in payload or payload[rule.source] is None:
                missing = rule.source not in payload
                code = ("MISSING_" if missing else "NULL_") + (
                    "REQUIRED" if rule.required else "OPTIONAL"
                )
                severity = "ERROR" if rule.required or rule.missing_policy == "error" else "WARNING"
                issues.append(DataQualityIssue(code, rule.target, severity))
                continue
            raw = payload[rule.source]
            try:
                if rule.transform == "timestamp":
                    values[rule.target], _ = _parse_timestamp(raw, self._config)
                elif rule.transform == "decimal":
                    values[rule.target] = parse_exact_amount(raw)
                elif type(raw) is not str or not raw or raw != raw.strip():
                    raise ValueError
                elif rule.transform == "text":
                    values[rule.target] = raw
                elif rule.transform == "currency":
                    code = self._config.currency_map.get(raw, raw)
                    if code not in self._config.allowed_currencies:
                        raise ValueError
                    values[rule.target] = code
                else:
                    mapping = {
                        "transaction_type": self._config.transaction_type_map,
                        "direction": self._config.direction_map,
                        "transfer_scope": self._config.transfer_scope_map,
                        "lifecycle_status": self._config.lifecycle_status_map,
                    }[rule.transform]
                    values[rule.target] = mapping[raw]
            except (ValueError, KeyError, PydanticCustomError):
                issues.append(DataQualityIssue(
                    "INVALID_TIMESTAMP" if rule.transform == "timestamp" else
                    "INVALID_AMOUNT" if rule.transform == "decimal" else "INVALID_SOURCE_VALUE",
                    rule.target,
                ))
        if any(issue.severity == "ERROR" for issue in issues):
            return PostingAdaptationResult(None, None, tuple(issues))
        status = values.pop("lifecycle_status", None)
        try:
            posting = BankingPostingV2.model_validate(values)
        except ValidationError as error:
            for item in error.errors(include_input=False):
                field = str(item["loc"][0]) if item["loc"] else None
                issues.append(DataQualityIssue("INVALID_POSTING_FIELD", field))
            return PostingAdaptationResult(None, None, tuple(issues))
        return PostingAdaptationResult(posting, status, tuple(issues))
