"""Reviewed reference feature definitions; none are bank-specific model claims."""

from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum

from fraudguard.contracts.transaction import TransactionType


class FeatureCategory(StrEnum):
    TRANSACTIONAL = "TRANSACTIONAL"
    TEMPORAL = "TEMPORAL"
    BEHAVIORAL = "BEHAVIORAL"
    BENEFICIARY = "BENEFICIARY"
    GRAPH = "GRAPH"
    AML = "AML"


class ImplementationStatus(StrEnum):
    IMPLEMENTED = "IMPLEMENTED"
    PROPOSED = "PROPOSED"
    DEFERRED = "DEFERRED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class FeatureDefinition:
    identifier: str
    version: str
    business_definition: str
    category: FeatureCategory
    data_type: str
    source_fields: tuple[str, ...]
    formula: str
    window: timedelta | None
    currency_semantics: str
    entity_scope: str
    availability_conditions: str
    missing_policy: str
    cold_start: str
    leakage_considerations: str
    compatible_transaction_types: tuple[TransactionType, ...]
    relevance: tuple[str, ...]
    implementation_status: ImplementationStatus
    swiss_confirmation: str = "UNCONFIRMED"


_HISTORY_FIELDS = (
    "bank_namespace", "source_account_token", "event_time", "ingested_at",
    "data_available_at", "transaction_status",
)
_ALL_TYPES = tuple(TransactionType)


def _definition(
    identifier: str,
    meaning: str,
    category: FeatureCategory,
    data_type: str,
    source_fields: tuple[str, ...],
    formula: str,
    *,
    window: timedelta | None = None,
    currency: str = "Not monetary",
    scope: str = "Target transaction",
    available: str = "Target available at decision cutoff",
    missing: str = "MISSING_INPUT",
    cold: str = "Available from target; optional input may be missing",
    leakage: str = "Use target fields known at decision cutoff only",
    types: tuple[TransactionType, ...] = _ALL_TYPES,
    relevance: tuple[str, ...] = ("FRAUD",),
    status: ImplementationStatus = ImplementationStatus.IMPLEMENTED,
) -> FeatureDefinition:
    return FeatureDefinition(
        identifier, "1", meaning, category, data_type, source_fields, formula, window,
        currency, scope, available, missing, cold, leakage, types, relevance, status,
    )


def reference_definitions() -> tuple[FeatureDefinition, ...]:
    h1 = timedelta(hours=1)
    h24 = timedelta(hours=24)
    d30 = timedelta(days=30)
    history = dict(
        scope="Tenant and source account",
        available=(
            "Complete certified window known by cutoff; "
            "prior posted events available by cutoff"
        ),
        missing="HISTORY_UNAVAILABLE or INSUFFICIENT_HISTORY",
        cold=(
            "No certified history is unavailable; "
            "certified empty history yields genuine zero counts"
        ),
        leakage=(
            "[target event time - window, target event time); "
            "availability <= cutoff; no equal-time events"
        ),
    )
    beneficiary_history = history | {
        "missing": (
            "MISSING_INPUT for absent target or prior beneficiary; "
            "HISTORY_UNAVAILABLE or INSUFFICIENT_HISTORY for coverage; "
            "NOT_APPLICABLE on non-transfer targets"
        ),
        "cold": "No available history or missing token never proves a new beneficiary",
    }
    future_graph = dict(
        scope="Tenant account graph",
        available="Not implemented; no output value",
        missing="Not computed",
        cold="Not evaluated",
        leakage="Requires a separately validated point-in-time graph snapshot",
    )
    definitions = [
        _definition("amount_signed", "Signed balance impact", FeatureCategory.TRANSACTIONAL,
                    "decimal", ("amount", "currency"), "amount, exact Decimal",
                    currency="Original currency; no FX conversion"),
        _definition("amount_abs", "Absolute transaction amount", FeatureCategory.TRANSACTIONAL,
                    "decimal", ("amount", "currency"), "abs(amount), exact Decimal",
                    currency="Original currency; no FX conversion"),
        _definition("log_amount", "Natural log of one plus absolute amount",
                    FeatureCategory.TRANSACTIONAL, "decimal", ("amount", "currency"),
                    "ln(1 + abs(amount)), Decimal precision 96, half-even to 12 places",
                    currency=(
                        "Numerical transform of original-currency amount; "
                        "never compare across FX"
                    )),
        _definition("direction", "Balance impact direction", FeatureCategory.TRANSACTIONAL,
                    "categorical", ("direction",), "direction.value; no learned encoding"),
        _definition("transaction_type", "Canonical transaction kind",
                    FeatureCategory.TRANSACTIONAL, "categorical", ("transaction_type",),
                    "transaction_type.value; no learned encoding"),
        _definition("currency", "Original transaction currency", FeatureCategory.TRANSACTIONAL,
                    "categorical", ("currency",), "currency code, unchanged",
                    currency="Original code; no conversion"),
        _definition("payment_channel", "Known interaction channel",
                    FeatureCategory.TRANSACTIONAL, "categorical", ("payment_channel",),
                    "payment_channel.value unless absent or UNKNOWN",
                    cold="MISSING_INPUT for absent or UNKNOWN channel"),
        _definition("device_present", "Device token available for this event",
                    FeatureCategory.TRANSACTIONAL, "boolean", ("device_token",),
                    "True when an authorized device token is supplied",
                    cold="MISSING_INPUT when device token is absent; no novelty claim"),
        _definition("hour_of_day", "Event hour in configured zone", FeatureCategory.TEMPORAL,
                    "integer", ("event_time",), "event_time.astimezone(configured_zone).hour"),
        _definition("day_of_week", "Event weekday, Monday zero", FeatureCategory.TEMPORAL,
                    "integer", ("event_time",), "event_time.astimezone(configured_zone).weekday()"),
        _definition("is_weekend", "Event on Saturday or Sunday", FeatureCategory.TEMPORAL,
                    "boolean", ("event_time",), "day_of_week >= 5"),
        _definition("hour_sin", "Cyclic event hour sine", FeatureCategory.TEMPORAL,
                    "decimal", ("event_time",), "sin(2*pi*hour/24), half-even to 12 places"),
        _definition("hour_cos", "Cyclic event hour cosine", FeatureCategory.TEMPORAL,
                    "decimal", ("event_time",), "cos(2*pi*hour/24), half-even to 12 places"),
    ]
    for identifier, window, meaning in (
        ("tx_count_1h", h1, "Prior posted transaction count over one hour"),
        ("tx_count_24h", h24, "Prior posted transaction count over 24 hours"),
        ("tx_count_30d", d30, "Prior posted transaction count over 30 days"),
    ):
        definitions.append(_definition(
            identifier, meaning, FeatureCategory.BEHAVIORAL, "integer", _HISTORY_FIELDS,
            "count(prior POSTED account transactions), all currencies; counts only",
            window=window, **history,
        ))
    definitions.extend([
        _definition("amount_mean_30d", "Mean absolute prior amount in target currency",
                    FeatureCategory.BEHAVIORAL, "decimal", (*_HISTORY_FIELDS, "amount", "currency"),
                    "sum(abs(amount)) / n, same currency, n >= 1; half-even to 12 places",
                    window=d30, currency="Target currency only", **history),
        _definition("amount_stddev_30d", "Population dispersion of prior absolute amounts",
                    FeatureCategory.BEHAVIORAL, "decimal", (*_HISTORY_FIELDS, "amount", "currency"),
                    "sqrt(sum((abs(amount)-mean)^2)/n), same currency, n >= 2; 12 places",
                    window=d30, currency="Target currency only", **history),
        _definition("time_since_last_30d_seconds", "Seconds since latest eligible prior event",
                    FeatureCategory.BEHAVIORAL, "decimal", _HISTORY_FIELDS,
                    "target.event_time - max(prior.event_time), n >= 1; exact microseconds",
                    window=d30, **history),
        _definition("outgoing_transfer_count_30d", "Prior posted outgoing transfers",
                    FeatureCategory.BEHAVIORAL, "integer", (*_HISTORY_FIELDS, "transaction_type"),
                    "count(prior POSTED TRANSFER), all currencies; counts only",
                    window=d30, **history),
        _definition("amount_deviation_30d", "Absolute distance from historical mean",
                    FeatureCategory.BEHAVIORAL, "decimal", (*_HISTORY_FIELDS, "amount", "currency"),
                    "abs(abs(target.amount) - mean prior abs amount), same currency, n >= 2",
                    window=d30, currency="Target currency only", **history),
        _definition("distinct_beneficiaries_30d",
                    "Distinct known beneficiary tokens on prior transfers",
                    FeatureCategory.BENEFICIARY, "integer", (*_HISTORY_FIELDS, "transaction_type",
                    "beneficiary_token"),
                    "count(distinct beneficiary_token on prior POSTED TRANSFER)",
                    window=d30, **(beneficiary_history | {
                        "missing": (
                            "MISSING_INPUT for absent prior beneficiary; "
                            "HISTORY_UNAVAILABLE or INSUFFICIENT_HISTORY for coverage"
                        )
                    })),
        _definition("beneficiary_observed_30d", "Target beneficiary observed on prior transfers",
                    FeatureCategory.BENEFICIARY, "boolean", (*_HISTORY_FIELDS, "transaction_type",
                    "beneficiary_token"),
                    "target beneficiary token in prior POSTED TRANSFER tokens",
                    window=d30, types=(TransactionType.TRANSFER,), **beneficiary_history),
        _definition("previous_transfers_to_beneficiary_30d",
                    "Prior transfers to the same beneficiary token", FeatureCategory.BENEFICIARY,
                    "integer", (*_HISTORY_FIELDS, "transaction_type", "beneficiary_token"),
                    "count(prior POSTED TRANSFER with same beneficiary_token)",
                    window=d30, types=(TransactionType.TRANSFER,), **beneficiary_history),
        _definition("graph_outgoing_fan_out_24h", "Distinct outgoing destinations",
                    FeatureCategory.GRAPH, "integer",
                    (*_HISTORY_FIELDS, "transaction_type", "destination_account_token"),
                    "Proposed point-in-time outgoing-only graph count", window=h24,
                    status=ImplementationStatus.PROPOSED, relevance=("GRAPH", "AML"),
                    **future_graph),
        _definition("aml_case_pattern_30d", "Validated AML scenario pattern",
                    FeatureCategory.AML, "categorical", _HISTORY_FIELDS,
                    "Deferred until scenario approval and outcome-time contract", window=d30,
                    status=ImplementationStatus.DEFERRED, relevance=("AML",),
                    **(future_graph | {"scope": "Tenant account and approved AML case history"})),
        _definition("graph_net_flow_30d", "Complete account inflow and outflow",
                    FeatureCategory.GRAPH, "decimal", _HISTORY_FIELDS,
                    "Requires incoming-transfer contract revision", window=d30,
                    currency="Blocked; no approved FX policy or complete incoming flow",
                    status=ImplementationStatus.BLOCKED, relevance=("GRAPH", "AML"),
                    **future_graph),
        _definition("aml_circulation_30d", "Complete cyclic financial flow",
                    FeatureCategory.AML, "decimal", _HISTORY_FIELDS,
                    "Requires incoming-transfer contract and point-in-time graph", window=d30,
                    currency="Blocked; no approved FX policy or complete incoming flow",
                    status=ImplementationStatus.BLOCKED, relevance=("AML", "GRAPH"),
                    **future_graph),
    ])
    return tuple(definitions)
