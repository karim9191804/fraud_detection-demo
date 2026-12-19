"""Deterministic, configured external-to-canonical transaction adapter."""

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from types import MappingProxyType
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from fraudguard.adapters.config import FieldMapping, GenericAdapterConfig
from fraudguard.contracts.data_quality import AdaptationResult, DataQualityIssue
from fraudguard.contracts.transaction import (
    TRANSACTION_SCHEMA_VERSION,
    CanonicalTransaction,
    normalize_utc,
    parse_complete_iso_timestamp,
    parse_exact_amount,
)


class _SourceValueError(ValueError):
    def __init__(self, code: str = "INVALID_SOURCE_VALUE") -> None:
        self.code = code
        super().__init__(code)


def _parse_timestamp(value: object, config: GenericAdapterConfig) -> tuple[datetime, str]:
    if type(value) is not str:
        raise _SourceValueError("INVALID_TIMESTAMP")
    try:
        if config.timestamp_format == "iso8601":
            parsed = parse_complete_iso_timestamp(value)
        else:
            parsed = datetime.strptime(value, config.timestamp_format)
        if parsed.tzinfo is None:
            if config.source_timezone is None:
                raise _SourceValueError("INVALID_TIMESTAMP")
            zone = ZoneInfo(config.source_timezone)
            first = parsed.replace(tzinfo=zone, fold=0)
            second = parsed.replace(tzinfo=zone, fold=1)
            first_roundtrip = normalize_utc(first).astimezone(zone).replace(tzinfo=None)
            second_roundtrip = normalize_utc(second).astimezone(zone).replace(tzinfo=None)
            if first_roundtrip != parsed or second_roundtrip != parsed:
                raise _SourceValueError("INVALID_TIMESTAMP")
            if first.utcoffset() != second.utcoffset():
                raise _SourceValueError("INVALID_TIMESTAMP")
            parsed = first
            original_zone = config.source_timezone
        else:
            offset = parsed.strftime("%z")
            original_zone = f"{offset[:3]}:{offset[3:]}"
        return normalize_utc(parsed), original_zone
    except (PydanticCustomError, ValueError, OverflowError, OSError):
        raise _SourceValueError("INVALID_TIMESTAMP") from None


class GenericAdapter:
    def __init__(
        self,
        config: GenericAdapterConfig,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._currency_map = MappingProxyType(dict(config.currency_map))
        self._transaction_type_map = MappingProxyType(dict(config.transaction_type_map))
        self._direction_map = MappingProxyType(dict(config.direction_map))
        self._channel_map = MappingProxyType(dict(config.channel_map))
        self._status_map = MappingProxyType(dict(config.status_map))
        serialized = json.dumps(
            config.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        self.config_id = sha256(serialized.encode("utf-8")).hexdigest()
        self._clock = clock

    @property
    def config(self) -> GenericAdapterConfig:
        """Return a copy; callers cannot mutate the validated runtime snapshot."""
        return self._config.model_copy(deep=True)

    @property
    def schema_id(self) -> str:
        return self._config.schema_id

    @property
    def adapter_version(self) -> str:
        return self._config.adapter_version

    def _convert(self, value: object, rule: FieldMapping) -> object:
        if rule.transform == "decimal":
            try:
                return parse_exact_amount(
                    value,
                    max_characters=self._config.amount_max_characters,
                    max_digits=self._config.amount_max_digits,
                    max_fractional_digits=self._config.amount_max_fractional_digits,
                )
            except PydanticCustomError:
                raise _SourceValueError("INVALID_AMOUNT") from None
        if type(value) is not str or not value.strip():
            raise _SourceValueError()
        if rule.transform == "text":
            return value
        if rule.transform == "currency":
            code = self._currency_map.get(value, value.upper())
            if code not in self._config.allowed_currencies:
                raise _SourceValueError()
            return code
        maps = {
            "transaction_type": self._transaction_type_map,
            "direction": self._direction_map,
            "payment_channel": self._channel_map,
            "transaction_status": self._status_map,
        }
        if rule.transform in maps:
            try:
                return maps[rule.transform][value]
            except KeyError:
                raise _SourceValueError() from None
        raise _SourceValueError()

    def adapt(self, payload: Mapping[str, object], *, schema_id: str) -> AdaptationResult:
        if schema_id != self.schema_id:
            return AdaptationResult(None, (DataQualityIssue("UNSUPPORTED_SOURCE_SCHEMA"),))
        if not isinstance(payload, Mapping):
            return AdaptationResult(None, (DataQualityIssue("INVALID_PAYLOAD"),))
        expected = {rule.source for rule in self._config.mappings}
        if set(payload) - expected:
            return AdaptationResult(None, (DataQualityIssue("UNMAPPED_SOURCE_FIELD"),))
        ingested_at = self._clock()
        try:
            ingested_at = normalize_utc(ingested_at)
        except (PydanticCustomError, AttributeError, TypeError):
            return AdaptationResult(None, (DataQualityIssue("INVALID_TRUSTED_CLOCK"),))
        canonical: dict[str, object] = {
            "schema_version": TRANSACTION_SCHEMA_VERSION,
            "bank_namespace": self._config.bank_namespace,
            "ingested_at": ingested_at,
        }
        issues: list[DataQualityIssue] = []
        for rule in self._config.mappings:
            if rule.source not in payload:
                code = "MISSING_REQUIRED" if rule.required else "MISSING_OPTIONAL"
                severity = "ERROR" if rule.required or rule.missing_policy == "error" else "WARNING"
                issues.append(DataQualityIssue(code, rule.target, severity))
                continue
            value = payload[rule.source]
            if value is None:
                code = "NULL_REQUIRED" if rule.required else "NULL_OPTIONAL"
                severity = "ERROR" if rule.required or rule.missing_policy == "error" else "WARNING"
                issues.append(DataQualityIssue(code, rule.target, severity))
                continue
            try:
                if rule.transform == "timestamp":
                    canonical[rule.target], canonical["source_timezone"] = _parse_timestamp(
                        value, self._config
                    )
                else:
                    canonical[rule.target] = self._convert(value, rule)
            except _SourceValueError as error:
                issues.append(DataQualityIssue(error.code, rule.target))
        if any(issue.severity == "ERROR" for issue in issues):
            return AdaptationResult(None, tuple(issues))
        try:
            transaction = CanonicalTransaction.model_validate(canonical)
        except ValidationError as error:
            for item in error.errors(include_input=False):
                location = item["loc"]
                field = (
                    str(location[0])
                    if location and location[0] in CanonicalTransaction.model_fields
                    else None
                )
                code = item["type"] if str(item["type"]).isupper() else "INVALID_CANONICAL_FIELD"
                issues.append(DataQualityIssue(code, field))
            return AdaptationResult(None, tuple(issues))
        return AdaptationResult(transaction, tuple(issues))
