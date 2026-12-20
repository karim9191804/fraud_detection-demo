"""Synthetic point-in-time feature and parity regressions."""

from csv import DictReader
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Context, Decimal, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.contracts.feature import (
    CoverageStatus,
    FeatureExecutionConfig,
    FeatureResult,
    FeatureStatus,
    FeatureValue,
)
from fraudguard.contracts.transaction import CanonicalTransaction
from fraudguard.feature_store import CoverageInterval, MemoryHistoricalStore
from fraudguard.features import (
    REFERENCE_REGISTRY,
    FeatureEngine,
    FeatureRegistry,
    FeatureSet,
    offline_replay,
    online_simulation,
)

NOW = datetime(2026, 3, 10, 12, tzinfo=UTC)


def tx(
    transaction_id: str = "target",
    *,
    event_time: datetime = NOW,
    ingested_at: datetime | None = None,
    data_available_at: datetime | None = None,
    amount: str = "-20",
    currency: str = "CHF",
    bank_namespace: str = "tenant-a",
    source_account_token: str = "account-a",
    transaction_type: str = "TRANSFER",
    transaction_status: str | None = "POSTED",
    beneficiary_token: str | None = "beneficiary-a",
    destination_account_token: str | None = "destination-a",
    device_token: str | None = None,
    payment_channel: str | None = None,
) -> CanonicalTransaction:
    return CanonicalTransaction.model_validate(
        {
            "schema_version": "1",
            "bank_namespace": bank_namespace,
            "transaction_id": transaction_id,
            "amount": amount,
            "currency": currency,
            "direction": "DEBIT" if amount.startswith("-") else "CREDIT",
            "transaction_type": transaction_type,
            "event_time": event_time,
            "ingested_at": ingested_at or event_time,
            "data_available_at": data_available_at,
            "source_account_token": source_account_token,
            "transaction_status": transaction_status,
            "beneficiary_token": beneficiary_token,
            "destination_account_token": destination_account_token,
            "device_token": device_token,
            "payment_channel": payment_channel,
        }
    )


def covered_store(
    *events: CanonicalTransaction, start: datetime | None = None
) -> MemoryHistoricalStore:
    store = MemoryHistoricalStore()
    for event in events:
        store.ingest(event)
    store.declare_coverage(
        CoverageInterval("tenant-a", "account-a", start or NOW - timedelta(days=31), NOW, NOW)
    )
    return store


def value(result, feature_id):
    return result.by_id(feature_id).value


def status(result, feature_id):
    return result.by_id(feature_id).status


def test_registry_is_ordered_versioned_and_rejects_ambiguous_definitions():
    feature_set = REFERENCE_REGISTRY.feature_set()
    assert feature_set.identifier == "banking-reference"
    assert feature_set.version == "1"
    assert feature_set.feature_ids == tuple(sorted(feature_set.feature_ids))
    assert len(feature_set.feature_ids) == len(set(feature_set.feature_ids))
    assert len(REFERENCE_REGISTRY.definitions) > len(feature_set.definitions)
    first = REFERENCE_REGISTRY.definitions[0]
    with pytest.raises(ValueError, match="Duplicate"):
        FeatureRegistry((first, replace(first, version="2")))
    with pytest.raises(ValueError, match="Incomplete"):
        FeatureRegistry((replace(first, formula=""),))
    with pytest.raises(ValueError, match="data type"):
        FeatureRegistry((replace(first, data_type="unknown"),))
    reversed_set = FeatureSet(feature_set.identifier, feature_set.version,
                              tuple(reversed(feature_set.definitions)))
    with pytest.raises(ValueError, match="ordering"):
        FeatureEngine(MemoryHistoricalStore(), feature_set=reversed_set)


def test_registry_csv_matches_executable_definitions():
    path = Path(__file__).resolve().parents[2] / "docs/FEATURE_REGISTRY.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(DictReader(stream))
    assert [row["feature_id"] for row in rows] == [
        item.identifier for item in REFERENCE_REGISTRY.definitions
    ]
    for row, item in zip(rows, REFERENCE_REGISTRY.definitions, strict=True):
        assert row["feature_version"] == item.version
        assert row["implementation_status"] == item.implementation_status.value
        assert row["source_fields"] == "|".join(item.source_fields)
        assert row["formula"] == item.formula
        assert row["missing_policy"] == item.missing_policy


def test_transactional_values_are_exact_and_categorical():
    target = tx(amount="-12.3400", device_token="device-a", payment_channel="MOBILE")
    result = FeatureEngine(covered_store()).compute(target, NOW)
    assert value(result, "amount_signed") == Decimal("-12.3400")
    assert value(result, "amount_abs") == Decimal("12.3400")
    assert value(result, "direction") == "DEBIT"
    assert value(result, "transaction_type") == "TRANSFER"
    assert value(result, "currency") == "CHF"
    assert value(result, "payment_channel") == "MOBILE"
    assert value(result, "device_present") is True
    assert isinstance(value(result, "log_amount"), Decimal)


def test_large_exact_amount_does_not_round_input_or_overflow_log():
    target = tx(amount="-" + "9" * 36)
    result = FeatureEngine(covered_store()).compute(target, NOW)
    assert value(result, "amount_abs") == Decimal("9" * 36)
    assert value(result, "log_amount").is_finite()


def test_large_amount_statistics_use_documented_precision():
    first_amount = "-" + "9" * 36
    second_amount = "-" + "9" * 35 + "8"
    first = tx("first", event_time=NOW - timedelta(minutes=10), amount=first_amount)
    second = tx("second", event_time=NOW - timedelta(minutes=20), amount=second_amount)
    result = FeatureEngine(covered_store(first, second)).compute(tx(amount=first_amount), NOW)
    with localcontext(Context(prec=96)):
        expected_mean = (
            Decimal(first_amount).copy_abs() + Decimal(second_amount).copy_abs()
        ) / 2
    assert value(result, "amount_mean_30d") == expected_mean
    assert value(result, "amount_stddev_30d") == Decimal("0.500000000000")


def test_missing_device_and_channel_are_not_false_or_numeric_risk_codes():
    result = FeatureEngine(covered_store()).compute(tx(), NOW)
    assert status(result, "device_present") is FeatureStatus.MISSING_INPUT
    assert status(result, "payment_channel") is FeatureStatus.MISSING_INPUT
    assert value(result, "device_present") is None
    assert result.by_id("device_present").missing_inputs == ("device_token",)


def test_utc_and_explicit_zurich_temporal_semantics():
    event_time = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)
    target = tx(event_time=event_time, ingested_at=NOW)
    utc = FeatureEngine(MemoryHistoricalStore()).compute(target, NOW)
    zurich = FeatureEngine(MemoryHistoricalStore(), timezone_name="Europe/Zurich").compute(
        target, NOW
    )
    assert value(utc, "hour_of_day") == 23
    assert value(zurich, "hour_of_day") == 0
    assert value(utc, "day_of_week") == 6
    assert value(zurich, "day_of_week") == 0
    assert value(utc, "is_weekend") is True
    assert value(zurich, "is_weekend") is False
    assert utc.feature_timezone == "UTC"
    assert zurich.feature_timezone == "Europe/Zurich"
    assert utc.feature_set_id == zurich.feature_set_id
    assert utc.feature_set_version == zurich.feature_set_version
    assert utc.execution_config_id != zurich.execution_config_id
    assert utc.manifest_compatibility_key != zurich.manifest_compatibility_key
    assert utc.execution_config.identity == utc.execution_config_id
    assert zurich.model_dump(mode="json")["feature_timezone"] == "Europe/Zurich"
    assert value(zurich, "hour_sin") == Decimal("0E-12")
    assert value(zurich, "hour_cos") == Decimal("1.000000000000")
    with pytest.raises(ValueError, match="timezone"):
        FeatureEngine(MemoryHistoricalStore(), timezone_name="Invalid/Zone")


def test_zurich_daylight_saving_conversion_is_explicit_and_stable():
    cutoff = datetime(2026, 3, 30, tzinfo=UTC)
    before = tx(event_time=datetime(2026, 3, 29, 0, 30, tzinfo=UTC), ingested_at=cutoff)
    after = tx(event_time=datetime(2026, 3, 29, 1, 30, tzinfo=UTC), ingested_at=cutoff)
    engine = FeatureEngine(MemoryHistoricalStore(), timezone_name="Europe/Zurich")
    assert value(engine.compute(before, cutoff), "hour_of_day") == 1
    assert value(engine.compute(after, cutoff), "hour_of_day") == 3
    before_result = engine.compute(before, cutoff)
    after_result = engine.compute(after, cutoff)
    assert before_result.feature_timezone == after_result.feature_timezone == "Europe/Zurich"
    assert before_result.execution_config_id == after_result.execution_config_id


def test_explicit_execution_config_is_traceable_and_validated():
    config = FeatureExecutionConfig(timezone_name="Europe/Zurich")
    result = FeatureEngine(MemoryHistoricalStore(), execution_config=config).compute(tx(), NOW)
    assert result.execution_config == config
    assert result.execution_config_id == config.identity
    assert len(config.identity) == 64
    assert result.execution_config.decimal_precision == 96
    assert result.execution_config.rounding_mode == "ROUND_HALF_EVEN"
    tampered = result.model_dump()
    tampered["execution_config_id"] = "0" * 64
    with pytest.raises(ValidationError, match="identity mismatch"):
        FeatureResult.model_validate(tampered)
    with pytest.raises(ValidationError):
        FeatureExecutionConfig(decimal_precision=5)
    with pytest.raises(ValueError, match="Conflicting"):
        FeatureEngine(MemoryHistoricalStore(), timezone_name="UTC", execution_config=config)


def test_window_start_is_inclusive_and_equal_time_is_excluded():
    start = tx("start", event_time=NOW - timedelta(hours=1))
    older = tx("older", event_time=NOW - timedelta(hours=1, microseconds=1))
    equal = tx("equal", event_time=NOW)
    result = FeatureEngine(covered_store(start, older, equal, tx())).compute(tx(), NOW)
    assert value(result, "tx_count_1h") == 1
    assert value(result, "tx_count_24h") == 2
    assert value(result, "time_since_last_30d_seconds") == Decimal("3600")


def test_future_transaction_cannot_change_past_features():
    prior = tx("prior", event_time=NOW - timedelta(minutes=20))
    base = covered_store(prior)
    before = FeatureEngine(base).compute(tx(), NOW)
    future = tx("future", event_time=NOW + timedelta(hours=1))
    base.ingest(future)
    after = FeatureEngine(base).compute(tx(), NOW)
    assert before == after


def test_late_arrival_and_late_availability_are_excluded():
    late_ingestion = tx(
        "late-ingestion", event_time=NOW - timedelta(minutes=30),
        ingested_at=NOW + timedelta(minutes=1),
    )
    late_availability = tx(
        "late-availability", event_time=NOW - timedelta(minutes=40),
        ingested_at=NOW - timedelta(minutes=20),
        data_available_at=NOW + timedelta(minutes=1),
    )
    result = FeatureEngine(covered_store(late_ingestion, late_availability)).compute(tx(), NOW)
    assert value(result, "tx_count_1h") == 0
    assert value(result, "outgoing_transfer_count_30d") == 0


def test_target_must_be_available_at_cutoff_and_cutoff_aware():
    target = tx(ingested_at=NOW + timedelta(minutes=1))
    engine = FeatureEngine(MemoryHistoricalStore())
    with pytest.raises(ValueError, match="unavailable"):
        engine.compute(target, NOW)
    with pytest.raises(ValueError, match="UTC-normalizable"):
        engine.compute(tx(), datetime(2026, 3, 10, 12))


def test_tenant_and_account_isolation_and_deterministic_arrival_order():
    own = tx("own", event_time=NOW - timedelta(minutes=10))
    other_tenant = tx("other-tenant", event_time=NOW - timedelta(minutes=8),
                      bank_namespace="tenant-b")
    other_account = tx("other-account", event_time=NOW - timedelta(minutes=6),
                       source_account_token="account-b")
    first = FeatureEngine(covered_store(own, other_tenant, other_account)).compute(tx(), NOW)
    second = FeatureEngine(covered_store(other_account, own, other_tenant)).compute(tx(), NOW)
    assert first == second
    assert value(first, "tx_count_1h") == 1


def test_duplicates_do_not_inflate_and_conflicts_are_rejected():
    event = tx("prior", event_time=NOW - timedelta(minutes=10))
    store = covered_store(event)
    assert store.ingest(event) is False
    assert value(FeatureEngine(store).compute(tx(), NOW), "tx_count_1h") == 1
    with pytest.raises(ValueError, match="Conflicting"):
        store.ingest(tx("prior", event_time=NOW - timedelta(minutes=10), amount="-30"))
    with pytest.raises(ValueError, match="conflicts"):
        FeatureEngine(store).compute(tx("prior", event_time=NOW - timedelta(minutes=5)), NOW)


def test_unverified_and_partial_history_are_not_zero():
    unavailable = FeatureEngine(MemoryHistoricalStore()).compute(tx(), NOW)
    assert status(unavailable, "tx_count_1h") is FeatureStatus.HISTORY_UNAVAILABLE
    assert value(unavailable, "tx_count_1h") is None
    partial = FeatureEngine(covered_store(start=NOW - timedelta(days=20))).compute(tx(), NOW)
    assert status(partial, "tx_count_30d") is FeatureStatus.INSUFFICIENT_HISTORY
    assert partial.by_id("tx_count_30d").coverage.status is CoverageStatus.PARTIAL
    assert value(partial, "tx_count_1h") == 0


def test_coverage_known_only_in_future_cannot_rewrite_past_result():
    store = MemoryHistoricalStore()
    store.declare_coverage(CoverageInterval(
        "tenant-a", "account-a", NOW - timedelta(days=31), NOW,
        NOW + timedelta(minutes=1),
    ))
    result = FeatureEngine(store).compute(tx(), NOW)
    assert status(result, "tx_count_30d") is FeatureStatus.HISTORY_UNAVAILABLE


def test_contiguous_coverage_intervals_are_complete_but_a_gap_is_partial():
    start = NOW - timedelta(days=30)
    midpoint = NOW - timedelta(days=15)
    complete = MemoryHistoricalStore()
    complete.declare_coverage(CoverageInterval("tenant-a", "account-a", start, midpoint, midpoint))
    complete.declare_coverage(CoverageInterval("tenant-a", "account-a", midpoint, NOW, NOW))
    assert value(FeatureEngine(complete).compute(tx(), NOW), "tx_count_30d") == 0
    gap = MemoryHistoricalStore()
    gap.declare_coverage(CoverageInterval("tenant-a", "account-a", start, midpoint, midpoint))
    gap.declare_coverage(CoverageInterval(
        "tenant-a", "account-a", midpoint + timedelta(microseconds=1), NOW, NOW
    ))
    assert status(FeatureEngine(gap).compute(tx(), NOW), "tx_count_30d") is (
        FeatureStatus.INSUFFICIENT_HISTORY
    )


def test_certified_empty_history_is_genuine_zero_but_statistics_need_history():
    result = FeatureEngine(covered_store()).compute(tx(), NOW)
    assert status(result, "tx_count_30d") is FeatureStatus.AVAILABLE
    assert value(result, "tx_count_30d") == 0
    assert status(result, "amount_mean_30d") is FeatureStatus.INSUFFICIENT_HISTORY
    assert value(result, "outgoing_transfer_count_30d") == 0
    assert value(result, "beneficiary_observed_30d") is False
    assert value(result, "previous_transfers_to_beneficiary_30d") == 0


def test_status_eligibility_excludes_non_posted_events():
    events = [
        tx(str(status), event_time=NOW - timedelta(minutes=index + 1),
           transaction_status=status)
        for index, status in enumerate(("PENDING", "REVERSED", "UNKNOWN", None))
    ]
    result = FeatureEngine(covered_store(*events)).compute(tx(), NOW)
    assert value(result, "tx_count_1h") == 0


def test_multi_currency_counts_are_safe_but_money_never_sums_fx():
    chf = tx("chf", event_time=NOW - timedelta(minutes=10), amount="-10")
    eur = tx("eur", event_time=NOW - timedelta(minutes=20), amount="-1000", currency="EUR")
    result = FeatureEngine(covered_store(chf, eur)).compute(tx(amount="-20"), NOW)
    assert value(result, "tx_count_1h") == 2
    assert value(result, "amount_mean_30d") == Decimal("10.000000000000")
    assert status(result, "amount_stddev_30d") is FeatureStatus.INSUFFICIENT_HISTORY


def test_historical_statistics_preserve_zero_as_available():
    first = tx("first", event_time=NOW - timedelta(minutes=10), amount="-10")
    second = tx("second", event_time=NOW - timedelta(minutes=20), amount="-30")
    result = FeatureEngine(covered_store(first, second)).compute(tx(amount="-20"), NOW)
    assert value(result, "amount_mean_30d") == Decimal("20.000000000000")
    assert value(result, "amount_stddev_30d") == Decimal("10.000000000000")
    assert value(result, "amount_deviation_30d") == Decimal("0E-12")
    assert status(result, "amount_deviation_30d") is FeatureStatus.AVAILABLE


def test_beneficiary_token_is_distinct_from_destination_account():
    first = tx("first", event_time=NOW - timedelta(minutes=10),
               beneficiary_token="beneficiary-x", destination_account_token="same-destination")
    second = tx("second", event_time=NOW - timedelta(minutes=20),
                beneficiary_token="beneficiary-y", destination_account_token="same-destination")
    target = tx(
        beneficiary_token="beneficiary-x", destination_account_token="different-destination"
    )
    result = FeatureEngine(covered_store(first, second)).compute(target, NOW)
    assert value(result, "distinct_beneficiaries_30d") == 2
    assert value(result, "beneficiary_observed_30d") is True
    assert value(result, "previous_transfers_to_beneficiary_30d") == 1


def test_missing_beneficiary_input_is_not_novelty():
    target = tx(beneficiary_token=None)
    result = FeatureEngine(covered_store()).compute(target, NOW)
    assert status(result, "beneficiary_observed_30d") is FeatureStatus.MISSING_INPUT
    assert value(result, "beneficiary_observed_30d") is None
    missing_prior = tx("prior", event_time=NOW - timedelta(minutes=10), beneficiary_token=None)
    result2 = FeatureEngine(covered_store(missing_prior)).compute(tx(), NOW)
    assert status(result2, "distinct_beneficiaries_30d") is FeatureStatus.MISSING_INPUT
    assert status(result2, "beneficiary_observed_30d") is FeatureStatus.MISSING_INPUT


def test_beneficiary_comparison_is_not_applicable_to_deposit_target():
    target = tx(transaction_type="DEPOSIT", amount="20", destination_account_token=None)
    result = FeatureEngine(covered_store()).compute(target, NOW)
    assert status(result, "beneficiary_observed_30d") is FeatureStatus.NOT_APPLICABLE
    without_coverage = FeatureEngine(MemoryHistoricalStore()).compute(target, NOW)
    assert status(without_coverage, "beneficiary_observed_30d") is FeatureStatus.NOT_APPLICABLE
    missing_target = FeatureEngine(MemoryHistoricalStore()).compute(
        tx(beneficiary_token=None), NOW
    )
    assert status(missing_target, "beneficiary_observed_30d") is FeatureStatus.MISSING_INPUT


def test_offline_and_online_paths_are_identical_for_same_snapshot_and_cutoff():
    prior = tx("prior", event_time=NOW - timedelta(minutes=30))
    future = tx("future", event_time=NOW + timedelta(hours=1))
    interval = CoverageInterval("tenant-a", "account-a", NOW - timedelta(days=31), NOW, NOW)
    online_store = MemoryHistoricalStore()
    for event in (future, prior):
        online_store.ingest(event)
    online_store.declare_coverage(interval)
    offline = offline_replay(tx(), NOW, (prior, future), (interval,))
    online = online_simulation(tx(), NOW, online_store)
    assert offline == online
    assert offline.model_dump(mode="json") == online.model_dump(mode="json")
    assert offline.feature_set_version == "1"
    assert [item.feature_id for item in offline.features] == list(
        REFERENCE_REGISTRY.feature_set().feature_ids
    )


def test_offline_online_parity_records_zurich_config_across_dst():
    cutoff = datetime(2026, 3, 30, tzinfo=UTC)
    target = tx(event_time=datetime(2026, 3, 29, 1, 30, tzinfo=UTC), ingested_at=cutoff)
    config = FeatureExecutionConfig(timezone_name="Europe/Zurich")
    offline = offline_replay(target, cutoff, (), (), execution_config=config)
    online = online_simulation(target, cutoff, MemoryHistoricalStore(), execution_config=config)
    assert offline == online
    assert offline.model_dump(mode="json") == online.model_dump(mode="json")
    assert offline.feature_timezone == "Europe/Zurich"
    assert value(offline, "hour_of_day") == 3


def test_decimal_results_and_serialization_ignore_ambient_context():
    previous = tx(
        "previous", event_time=NOW - timedelta(seconds=1234, microseconds=567890),
        amount="-12.3400",
    )
    target = tx(amount="-" + "9" * 36)
    store = covered_store(previous)
    baseline = FeatureEngine(store).compute(target, NOW)
    baseline_json = baseline.model_dump(mode="json")
    with localcontext(Context(prec=5, rounding=ROUND_DOWN)):
        constrained = FeatureEngine(store).compute(target, NOW)
        constrained_json = constrained.model_dump(mode="json")
        offline = offline_replay(
            target, NOW, (previous,),
            (CoverageInterval("tenant-a", "account-a", NOW - timedelta(days=31), NOW, NOW),),
        )
    assert value(baseline, "time_since_last_30d_seconds") == Decimal("1234.56789")
    assert baseline == constrained == offline
    assert baseline_json == constrained_json == offline.model_dump(mode="json")


def test_serialization_has_decimal_strings_and_no_label_or_score():
    result = FeatureEngine(covered_store()).compute(tx(), NOW)
    serialized = result.model_dump(mode="json")
    assert serialized["decision_cutoff"].startswith("2026-03-10T12:00:00")
    amount = next(item for item in serialized["features"] if item["feature_id"] == "amount_signed")
    assert amount["value"] == "-20"
    assert amount["status"] == "AVAILABLE"
    assert not {"fraud_label", "aml_label", "score", "decision"} & serialized.keys()
    with pytest.raises(ValidationError):
        FeatureValue(feature_id="unsafe", feature_version="1", value=1.2,
                     status=FeatureStatus.AVAILABLE)
