"""Deterministic, configured external-to-canonical transaction adapter."""

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from fraudguard.adapters.config import FieldMapping, GenericAdapterConfig
from fraudguard.contracts.data_quality import AdaptationResult, DataQualityIssue
from fraudguard.contracts.transaction import TRANSACTION_SCHEMA_VERSION, CanonicalTransaction


class _SourceValueError(ValueError):
    pass


def _parse_timestamp(value: object, config: GenericAdapterConfig) -> tuple[datetime, str]:
    if type(value) is not str:
        raise _SourceValueError
    try:
        if config.timestamp_format == "iso8601":
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        else:
            parsed = datetime.strptime(value, config.timestamp_format)
    except ValueError:
        raise _SourceValueError from None
    if parsed.tzinfo is None:
        if config.source_timezone is None:
            raise _SourceValueError
        zone = ZoneInfo(config.source_timezone)
        first = parsed.replace(tzinfo=zone, fold=0)
        second = parsed.replace(tzinfo=zone, fold=1)
        first_roundtrip = first.astimezone(UTC).astimezone(zone).replace(tzinfo=None)
        second_roundtrip = second.astimezone(UTC).astimezone(zone).replace(tzinfo=None)
        if first_roundtrip != parsed or second_roundtrip != parsed:
            raise _SourceValueError  # Ambiguous or nonexistent local wall time.
        if first.utcoffset() != second.utcoffset():
            raise _SourceValueError
        parsed = first
        original_zone = config.source_timezone
    else:
        offset = parsed.strftime("%z")
        original_zone = f"{offset[:3]}:{offset[3:]}"
    return parsed.astimezone(UTC), original_zone


class GenericAdapter:
    def __init__(
        self,
        config: GenericAdapterConfig,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.config = config
        self._clock = clock

    @property
    def schema_id(self) -> str:
        return self.config.schema_id

    @property
    def adapter_version(self) -> str:
        return self.config.adapter_version

    def _convert(self, value: object, rule: FieldMapping) -> object:
        if type(value) is not str or not value.strip():
            raise _SourceValueError
        if rule.transform == "text":
            return value
        if rule.transform == "decimal":
            try:
                return Decimal(value)
            except InvalidOperation:
                raise _SourceValueError from None
        if rule.transform == "currency":
            code = self.config.currency_map.get(value, value.upper())
            if code not in self.config.allowed_currencies:
                raise _SourceValueError
            return code
        maps = {
            "transaction_type": self.config.transaction_type_map,
            "direction": self.config.direction_map,
            "payment_channel": self.config.channel_map,
            "transaction_status": self.config.status_map,
        }
        if rule.transform in maps:
            try:
                return maps[rule.transform][value]
            except KeyError:
                raise _SourceValueError from None
        raise _SourceValueError

    def adapt(self, payload: Mapping[str, object], *, schema_id: str) -> AdaptationResult:
        if schema_id != self.schema_id:
            return AdaptationResult(None, (DataQualityIssue("UNSUPPORTED_SOURCE_SCHEMA"),))
        if not isinstance(payload, Mapping):
            return AdaptationResult(None, (DataQualityIssue("INVALID_PAYLOAD"),))
        expected = {rule.source for rule in self.config.mappings}
        if set(payload) - expected:
            return AdaptationResult(None, (DataQualityIssue("UNMAPPED_SOURCE_FIELD"),))
        ingested_at = self._clock()
        if type(ingested_at) is not datetime or ingested_at.utcoffset() is None:
            return AdaptationResult(None, (DataQualityIssue("INVALID_TRUSTED_CLOCK"),))
        canonical: dict[str, object] = {
            "schema_version": TRANSACTION_SCHEMA_VERSION,
            "bank_namespace": self.config.bank_namespace,
            "ingested_at": ingested_at,
        }
        issues: list[DataQualityIssue] = []
        for rule in self.config.mappings:
            if rule.source not in payload:
                code = "MISSING_REQUIRED" if rule.required else "MISSING_OPTIONAL"
                severity = "ERROR" if rule.required else "WARNING"
                issues.append(DataQualityIssue(code, rule.target, severity))
                continue
            value = payload[rule.source]
            if value is None:
                code = "NULL_REQUIRED" if rule.required else "NULL_OPTIONAL"
                severity = "ERROR" if rule.required else "WARNING"
                issues.append(DataQualityIssue(code, rule.target, severity))
                continue
            try:
                if rule.transform == "timestamp":
                    canonical[rule.target], canonical["source_timezone"] = _parse_timestamp(
                        value, self.config
                    )
                else:
                    canonical[rule.target] = self._convert(value, rule)
            except _SourceValueError:
                issues.append(DataQualityIssue("INVALID_SOURCE_VALUE", rule.target))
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
