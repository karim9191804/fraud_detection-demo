"""One point-in-time transformer shared by replay and online simulation."""

from datetime import datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from fraudguard.contracts.feature import (
    CoverageMetadata,
    CoverageStatus,
    FeatureExecutionConfig,
    FeatureExecutionConfigV2,
    FeatureResult,
    FeatureStatus,
    FeatureValue,
)
from fraudguard.contracts.transaction import (
    CanonicalTransaction,
    TransactionStatus,
    TransactionType,
    normalize_utc,
)
from fraudguard.core.temporal_provenance import load_zone_with_provenance
from fraudguard.feature_store.base import CoverageInterval, HistoricalStore
from fraudguard.features.registry import REFERENCE_REGISTRY, FeatureSet

_STAT_CONTEXT = Context(prec=96, rounding=ROUND_HALF_EVEN)
_TWELVE_PLACES = Decimal("0.000000000001")
_PI = Decimal(
    "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899"
)
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)
_MONTH = timedelta(days=30)


def _rounded(value: Decimal) -> Decimal:
    with localcontext(_STAT_CONTEXT):
        return value.quantize(_TWELVE_PLACES)


def _cyclic_hour(hour: int) -> tuple[Decimal, Decimal]:
    """Fixed-precision Decimal Taylor series avoids platform-dependent libm values."""
    with localcontext(_STAT_CONTEXT):
        x = Decimal(2) * _PI * Decimal(hour) / Decimal(24)
        sine = Decimal(0)
        cosine = Decimal(0)
        sin_term = x
        cos_term = Decimal(1)
        for index in range(40):
            sine += sin_term
            cosine += cos_term
            sin_term *= -(x * x) / Decimal((2 * index + 2) * (2 * index + 3))
            cos_term *= -(x * x) / Decimal((2 * index + 1) * (2 * index + 2))
        return _rounded(sine), _rounded(cosine)


def _seconds(delta: timedelta) -> Decimal:
    with localcontext(_STAT_CONTEXT):
        return (
            Decimal(delta.days * 86400 + delta.seconds)
            + Decimal(delta.microseconds) / Decimal(1_000_000)
        )


def _coverage(
    intervals: tuple[CoverageInterval, ...], start: datetime, end: datetime
) -> CoverageMetadata:
    overlapping = tuple(item for item in intervals if item.end > start and item.start < end)
    if not overlapping:
        return CoverageMetadata(status=CoverageStatus.UNKNOWN, window_start=start, window_end=end)
    ordered = sorted(overlapping, key=lambda item: (item.start, item.end))
    cursor = start
    for item in ordered:
        if item.start > cursor:
            break
        if item.end > cursor:
            cursor = item.end
    status = CoverageStatus.COMPLETE if cursor >= end else CoverageStatus.PARTIAL
    return CoverageMetadata(
        status=status,
        window_start=start,
        window_end=end,
        covered_from=min(item.start for item in overlapping),
        covered_until=max(item.end for item in overlapping),
        known_at=max(item.known_at for item in overlapping),
    )


class FeatureEngine:
    def __init__(
        self,
        store: HistoricalStore,
        *,
        timezone_name: str | None = None,
        feature_set: FeatureSet | None = None,
        execution_config: FeatureExecutionConfig | FeatureExecutionConfigV2 | None = None,
    ) -> None:
        if execution_config is not None and not isinstance(
            execution_config, FeatureExecutionConfig
        ):
            raise ValueError("Invalid feature execution configuration")
        if execution_config is not None and timezone_name is not None:
            if execution_config.timezone_name != timezone_name:
                raise ValueError("Conflicting feature timezones")
        try:
            self._execution_config = execution_config or FeatureExecutionConfig(
                timezone_name=timezone_name if timezone_name is not None else "UTC"
            )
        except ValidationError:
            raise ValueError("Unknown feature timezone") from None
        if isinstance(self._execution_config, FeatureExecutionConfigV2):
            self._zone, actual = load_zone_with_provenance(self._execution_config.timezone_name)
            if (
                actual.source != self._execution_config.tzdb_source
                or actual.sha256 != self._execution_config.tzdb_sha256
                or actual.verified != self._execution_config.tzdb_verified
                or actual.tzdata_package_version
                != self._execution_config.tzdata_package_version
            ):
                raise ValueError("Runtime timezone database differs from execution configuration")
        else:
            self._zone = ZoneInfo(self._execution_config.timezone_name)
        self._store = store
        self._feature_set = feature_set or REFERENCE_REGISTRY.feature_set()
        if self._feature_set != REFERENCE_REGISTRY.feature_set():
            raise ValueError("Unsupported feature set definition or ordering")

    def compute(self, target: CanonicalTransaction, decision_cutoff: datetime) -> FeatureResult:
        if not isinstance(target, CanonicalTransaction) or type(decision_cutoff) is not datetime:
            raise ValueError("Canonical target and aware decision cutoff required")
        try:
            cutoff = normalize_utc(decision_cutoff)
        except PydanticCustomError:
            raise ValueError("Aware, UTC-normalizable decision cutoff required") from None
        if target.effective_available_at > cutoff:
            raise ValueError("Target unavailable at decision cutoff")
        stored_target = self._store.get(target.bank_namespace, target.transaction_id)
        if stored_target is not None and stored_target != target:
            raise ValueError("Target conflicts with stored transaction")

        values: dict[str, FeatureValue] = {}

        def put(
            feature_id: str,
            value: Decimal | int | str | bool | None = None,
            status: FeatureStatus = FeatureStatus.AVAILABLE,
            *,
            coverage: CoverageMetadata | None = None,
            missing: tuple[str, ...] = (),
        ) -> None:
            values[feature_id] = FeatureValue(
                feature_id=feature_id,
                feature_version="1",
                value=value,
                status=status,
                coverage=coverage,
                missing_inputs=missing,
            )

        # Transactional values retain their original currency and exact Decimal amount.
        put("amount_signed", target.amount)
        put("amount_abs", target.amount.copy_abs())
        with localcontext(_STAT_CONTEXT):
            put("log_amount", _rounded((Decimal(1) + target.amount.copy_abs()).ln()))
        put("direction", target.direction.value)
        put("transaction_type", target.transaction_type.value)
        put("currency", target.currency)
        if target.payment_channel is None or target.payment_channel.value == "UNKNOWN":
            put("payment_channel", status=FeatureStatus.MISSING_INPUT, missing=("payment_channel",))
        else:
            put("payment_channel", target.payment_channel.value)
        if target.device_token is None:
            put("device_present", status=FeatureStatus.MISSING_INPUT, missing=("device_token",))
        else:
            put("device_present", True)

        local_time = target.event_time.astimezone(self._zone)
        hour = local_time.hour
        weekday = local_time.weekday()
        sine, cosine = _cyclic_hour(hour)
        put("hour_of_day", hour)
        put("day_of_week", weekday)
        put("is_weekend", weekday >= 5)
        put("hour_sin", sine)
        put("hour_cos", cosine)

        intervals = self._store.coverage_known_at(
            target.bank_namespace, target.source_account_token, cutoff
        )
        windows: dict[str, tuple[tuple[CanonicalTransaction, ...], CoverageMetadata]] = {}
        for name, duration in (("1h", _HOUR), ("24h", _DAY), ("30d", _MONTH)):
            try:
                start = target.event_time - duration
            except OverflowError:
                raise ValueError("Historical window exceeds timestamp range") from None
            coverage = _coverage(intervals, start, target.event_time)
            history = tuple(
                event for event in self._store.events_before(target, cutoff, start)
                if event.transaction_status is TransactionStatus.POSTED
            )
            windows[name] = history, coverage

        def history_status(coverage: CoverageMetadata) -> FeatureStatus | None:
            if coverage.status is CoverageStatus.UNKNOWN:
                return FeatureStatus.HISTORY_UNAVAILABLE
            if coverage.status is CoverageStatus.PARTIAL:
                return FeatureStatus.INSUFFICIENT_HISTORY
            return None

        for name, feature_id in (
            ("1h", "tx_count_1h"), ("24h", "tx_count_24h"), ("30d", "tx_count_30d")
        ):
            history, coverage = windows[name]
            unavailable = history_status(coverage)
            if unavailable:
                put(feature_id, status=unavailable, coverage=coverage,
                    missing=("historical_coverage",))
            else:
                put(feature_id, len(history), coverage=coverage)

        history30, coverage30 = windows["30d"]
        unavailable30 = history_status(coverage30)
        if unavailable30:
            for feature_id in (
                "amount_mean_30d", "amount_stddev_30d", "time_since_last_30d_seconds",
                "outgoing_transfer_count_30d", "amount_deviation_30d",
                "distinct_beneficiaries_30d",
            ):
                put(feature_id, status=unavailable30, coverage=coverage30,
                    missing=("historical_coverage",))
        else:
            same_currency = tuple(event for event in history30 if event.currency == target.currency)
            amounts = tuple(event.amount.copy_abs() for event in same_currency)
            with localcontext(_STAT_CONTEXT):
                if amounts:
                    mean = sum(amounts, Decimal(0)) / Decimal(len(amounts))
                    put("amount_mean_30d", _rounded(mean), coverage=coverage30)
                else:
                    mean = None
                    put("amount_mean_30d", status=FeatureStatus.INSUFFICIENT_HISTORY,
                        coverage=coverage30, missing=("same_currency_history",))
                if len(amounts) >= 2 and mean is not None:
                    variance = sum(((amount - mean) ** 2 for amount in amounts), Decimal(0))
                    dispersion = (variance / Decimal(len(amounts))).sqrt()
                    put("amount_stddev_30d", _rounded(dispersion), coverage=coverage30)
                    deviation = (target.amount.copy_abs() - mean).copy_abs()
                    put("amount_deviation_30d", _rounded(deviation), coverage=coverage30)
                else:
                    for feature_id in ("amount_stddev_30d", "amount_deviation_30d"):
                        put(feature_id, status=FeatureStatus.INSUFFICIENT_HISTORY,
                            coverage=coverage30, missing=("same_currency_history",))
            if history30:
                last = max(event.event_time for event in history30)
                put("time_since_last_30d_seconds", _seconds(target.event_time - last),
                    coverage=coverage30)
            else:
                put("time_since_last_30d_seconds", status=FeatureStatus.INSUFFICIENT_HISTORY,
                    coverage=coverage30, missing=("eligible_history",))
            transfers = tuple(
                event for event in history30 if event.transaction_type is TransactionType.TRANSFER
            )
            put("outgoing_transfer_count_30d", len(transfers), coverage=coverage30)
            if any(event.beneficiary_token is None for event in transfers):
                put("distinct_beneficiaries_30d", status=FeatureStatus.MISSING_INPUT,
                    coverage=coverage30, missing=("historical.beneficiary_token",))
            else:
                put("distinct_beneficiaries_30d",
                    len({event.beneficiary_token for event in transfers}), coverage=coverage30)
        # Target applicability and missing target identity take precedence over history coverage.
        for feature_id in (
            "beneficiary_observed_30d", "previous_transfers_to_beneficiary_30d"
        ):
            if target.transaction_type is not TransactionType.TRANSFER:
                put(feature_id, status=FeatureStatus.NOT_APPLICABLE, coverage=coverage30)
            elif target.beneficiary_token is None:
                put(feature_id, status=FeatureStatus.MISSING_INPUT, coverage=coverage30,
                    missing=("beneficiary_token",))
            elif unavailable30:
                put(feature_id, status=unavailable30, coverage=coverage30,
                    missing=("historical_coverage",))
            elif any(event.beneficiary_token is None for event in transfers):
                put(feature_id, status=FeatureStatus.MISSING_INPUT, coverage=coverage30,
                    missing=("historical.beneficiary_token",))
            else:
                matched = sum(
                    event.beneficiary_token == target.beneficiary_token for event in transfers
                )
                put(feature_id, bool(matched) if feature_id == "beneficiary_observed_30d"
                    else matched, coverage=coverage30)

        expected = set(self._feature_set.feature_ids)
        if set(values) != expected:
            raise RuntimeError("Feature implementation and feature set differ")
        return FeatureResult(
            bank_namespace=target.bank_namespace,
            transaction_id=target.transaction_id,
            feature_set_id=self._feature_set.identifier,
            feature_set_version=self._feature_set.version,
            feature_timezone=self._execution_config.timezone_name,
            execution_config=self._execution_config,
            execution_config_id=self._execution_config.identity,
            decision_cutoff=cutoff,
            features=tuple(values[item.identifier] for item in self._feature_set.definitions),
        )
