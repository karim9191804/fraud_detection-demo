"""Configured adapter tests with synthetic source payloads and a fixed trusted clock."""

import json
from datetime import UTC, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraudguard.adapters.banks.swiss_bank import SwissBankAdapter
from fraudguard.adapters.config import GenericAdapterConfig
from fraudguard.adapters.generic import GenericAdapter
from fraudguard.adapters.registry import AdapterRegistry

_CONFIG = Path(__file__).resolve().parents[2] / "configs/banks/generic.example.json"
_NOW = datetime(2026, 3, 1, 12, tzinfo=UTC)


def configuration():
    return json.loads(_CONFIG.read_text(encoding="utf-8"))


def adapter(config=None, clock=lambda: _NOW):
    return GenericAdapter(
        GenericAdapterConfig.model_validate(config or configuration()), clock=clock
    )


def payload(**changes):
    data = {
        "transaction_identifier": "tx-1",
        "payment_amount": "-12.3400",
        "ccy": "chf",
        "flow": "OUT",
        "kind": "TRANSFER",
        "booking_time": "2026-03-01T11:00:00+01:00",
        "debtor_account": "account-1",
        "creditor_account": "account-2",
    }
    data.update(changes)
    return data


def test_synthetic_mapping_and_decimal_currency_timestamp_normalization():
    result = adapter().adapt(payload(), schema_id="synthetic-bank-v1")
    assert result.valid
    tx = result.transaction
    assert str(tx.amount) == "-12.3400"
    assert tx.currency == "CHF"
    assert tx.event_time == datetime(2026, 3, 1, 10, tzinfo=UTC)
    assert tx.source_timezone == "+01:00"
    assert tx.ingested_at == _NOW
    assert tx.scoped_transaction_id == ("synthetic-bank", "tx-1")
    assert {issue.code for issue in result.issues} == {"MISSING_OPTIONAL"}


def test_optional_fields_are_not_fabricated():
    result = adapter().adapt(payload(beneficiary="beneficiary-1"), schema_id="synthetic-bank-v1")
    assert result.valid
    assert result.transaction.beneficiary_token == "beneficiary-1"
    assert result.transaction.device_token is None


def test_new_account_is_representable_without_history_or_novelty_claim():
    result = adapter().adapt(payload(debtor_account="new-account"), schema_id="synthetic-bank-v1")
    assert result.valid
    assert result.transaction.source_account_token == "new-account"
    assert not hasattr(result.transaction, "account_is_new")


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"transaction_identifier": ""}, "INVALID_SOURCE_VALUE"),
        ({"transaction_identifier": None}, "NULL_REQUIRED"),
        ({"payment_amount": "NaN"}, "INVALID_AMOUNT"),
        ({"payment_amount": "Infinity"}, "INVALID_AMOUNT"),
        ({"payment_amount": "0"}, "INVALID_AMOUNT"),
        ({"payment_amount": 1.2}, "INVALID_AMOUNT"),
        ({"ccy": "BTC"}, "INVALID_SOURCE_VALUE"),
        ({"kind": "UNKNOWN"}, "INVALID_SOURCE_VALUE"),
        ({"flow": "MAYBE"}, "INVALID_SOURCE_VALUE"),
        ({"booking_time": "bad-time"}, "INVALID_TIMESTAMP"),
        ({"booking_time": "2026-10-25T02:30:00"}, "INVALID_TIMESTAMP"),
        ({"booking_time": "2026-03-29T02:30:00"}, "INVALID_TIMESTAMP"),
    ],
)
def test_invalid_source_values_have_safe_reason_codes(changes, code):
    result = adapter().adapt(payload(**changes), schema_id="synthetic-bank-v1")
    assert not result.valid
    assert code in {issue.code for issue in result.issues}
    assert "bad-time" not in repr(result.issues)


def test_naive_unambiguous_time_requires_configured_zone():
    valid = adapter().adapt(
        payload(booking_time="2026-03-01T11:00:00"), schema_id="synthetic-bank-v1"
    )
    assert valid.valid and valid.transaction.source_timezone == "Europe/Zurich"
    config = configuration()
    config["source_timezone"] = None
    missing_zone = adapter(config).adapt(
        payload(booking_time="2026-03-01T11:00:00"), schema_id="synthetic-bank-v1"
    )
    assert not missing_zone.valid


def test_absent_null_unknown_and_zero_are_distinct():
    missing = payload()
    del missing["transaction_identifier"]
    assert (
        adapter().adapt(missing, schema_id="synthetic-bank-v1").issues[0].code == "MISSING_REQUIRED"
    )
    null_optional = adapter().adapt(payload(device=None), schema_id="synthetic-bank-v1")
    assert null_optional.valid
    assert "NULL_OPTIONAL" in {issue.code for issue in null_optional.issues}
    unknown = adapter().adapt(payload(channel="UNDECLARED"), schema_id="synthetic-bank-v1")
    assert unknown.valid and unknown.transaction.payment_channel.value == "UNKNOWN"
    zero = adapter().adapt(payload(payment_amount="0"), schema_id="synthetic-bank-v1")
    assert "INVALID_AMOUNT" in {issue.code for issue in zero.issues}


def test_missing_destination_and_original_reference_are_conditional():
    transfer = adapter().adapt(payload(creditor_account=None), schema_id="synthetic-bank-v1")
    assert "MISSING_DESTINATION" in {issue.code for issue in transfer.issues}
    refund = adapter().adapt(
        payload(kind="RETURN", flow="IN", payment_amount="12.34", creditor_account=None),
        schema_id="synthetic-bank-v1",
    )
    assert "MISSING_ORIGINAL_TRANSACTION" in {issue.code for issue in refund.issues}
    good_refund = adapter().adapt(
        payload(
            kind="RETURN",
            flow="IN",
            payment_amount="12.34",
            creditor_account=None,
            original_ref="prior-1",
        ),
        schema_id="synthetic-bank-v1",
    )
    assert good_refund.valid


def test_unmapped_label_or_model_output_is_rejected_without_echoing_raw_value():
    result = adapter().adapt(
        payload(isFraud="secret-customer-value"), schema_id="synthetic-bank-v1"
    )
    assert [issue.code for issue in result.issues] == ["UNMAPPED_SOURCE_FIELD"]
    assert "secret-customer-value" not in repr(result.issues)


def test_source_schema_and_trusted_clock_are_enforced():
    assert (
        adapter().adapt(payload(), schema_id="unknown").issues[0].code
        == "UNSUPPORTED_SOURCE_SCHEMA"
    )
    result = adapter(clock=lambda: datetime(2026, 3, 1)).adapt(
        payload(), schema_id="synthetic-bank-v1"
    )
    assert result.issues[0].code == "INVALID_TRUSTED_CLOCK"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda config: config["mappings"].append(config["mappings"][0]),
        lambda config: config["mappings"][0].update(target="ingested_at"),
        lambda config: config["mappings"][0].update(transform="eval"),
        lambda config: config["mappings"][0].update(source_type="decimal_string"),
        lambda config: config["mappings"][0].update(missing_policy="omit"),
        lambda config: config.update(adapter_version="2"),
        lambda config: config.update(source_timezone="bad/zone"),
        lambda config: config["mappings"].pop(0),
    ],
)
def test_invalid_mapping_configuration_is_rejected(mutator):
    config = configuration()
    mutator(config)
    with pytest.raises(ValidationError):
        GenericAdapterConfig.model_validate(config)


def test_registry_and_unconfigured_swiss_template():
    registry = AdapterRegistry()
    registry.register(adapter())
    with pytest.raises(ValueError):
        registry.register(adapter())
    with pytest.raises(KeyError):
        registry.get("unverified-dataset")
    swiss = SwissBankAdapter()
    registry.register(swiss)
    result = registry.get(swiss.schema_id).adapt(payload(), schema_id=swiss.schema_id)
    assert not result.valid and result.issues[0].code == "ADAPTER_NOT_CONFIGURED"


def test_bank_namespace_is_configured_not_taken_from_external_payload():
    config = configuration()
    config["bank_namespace"] = "another-bank"
    result = adapter(config).adapt(payload(), schema_id="synthetic-bank-v1")
    assert result.transaction.scoped_transaction_id == ("another-bank", "tx-1")


def test_identical_payload_and_clock_produce_identical_canonical_result():
    first = adapter().adapt(payload(), schema_id="synthetic-bank-v1")
    second = adapter().adapt(payload(), schema_id="synthetic-bank-v1")
    assert first == second


@pytest.mark.parametrize("raw", ["-1e3", "-1_000", " -12.34 ", "-" + "1" * 65, "-1.1234567890123"])
def test_adapter_and_direct_contract_reject_same_unsupported_money(raw):
    from fraudguard.contracts.transaction import CanonicalTransaction
    from tests.v2_contract.test_transaction import sample

    with pytest.raises(ValidationError):
        CanonicalTransaction.model_validate(sample(amount=raw))
    result = adapter().adapt(payload(payment_amount=raw), schema_id="synthetic-bank-v1")
    assert not result.valid
    assert "INVALID_AMOUNT" in {issue.code for issue in result.issues}


def test_configured_money_limits_can_be_stricter_without_silent_rounding():
    config = configuration()
    config["amount_max_characters"] = 7
    config["amount_max_digits"] = 5
    config["amount_max_fractional_digits"] = 2
    strict_adapter = adapter(config)
    assert strict_adapter.adapt(
        payload(payment_amount="-12.34"), schema_id="synthetic-bank-v1"
    ).valid
    result = strict_adapter.adapt(payload(payment_amount="-12.3400"), schema_id="synthetic-bank-v1")
    assert "INVALID_AMOUNT" in {issue.code for issue in result.issues}
    config["amount_max_fractional_digits"] = 13
    with pytest.raises(ValidationError):
        GenericAdapterConfig.model_validate(config)


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-03-01",
        "0001-01-01T00:00:00+01:00",
        "9999-12-31T23:59:59-01:00",
        "2026-03-01T11:00:00+15:00",
    ],
)
def test_direct_and_adapter_timestamp_boundary_errors(timestamp):
    from fraudguard.contracts.transaction import CanonicalTransaction
    from tests.v2_contract.test_transaction import sample

    with pytest.raises(ValidationError):
        CanonicalTransaction.model_validate(sample(event_time=timestamp))
    result = adapter().adapt(payload(booking_time=timestamp), schema_id="synthetic-bank-v1")
    assert "INVALID_TIMESTAMP" in {issue.code for issue in result.issues}


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-03-01T10:00:00+00:60",
        "2026-03-01T10:00:00+01:99",
        "2026-03-01T10:00:00-00:60",
        "2026-03-01T10:00:00+14:01",
        "2026-03-01T10:00:00-14:01",
    ],
)
def test_malformed_iso_offsets_fail_direct_and_adapter_validation(timestamp):
    from fraudguard.contracts.transaction import CanonicalTransaction
    from tests.v2_contract.test_transaction import sample

    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(event_time=timestamp))
    assert "INVALID_TIMESTAMP" in {item["type"] for item in error.value.errors()}
    result = adapter().adapt(payload(booking_time=timestamp), schema_id="synthetic-bank-v1")
    assert not result.valid
    assert "INVALID_TIMESTAMP" in {issue.code for issue in result.issues}


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-03-01T10:00:00Z",
        "2026-03-01T10:00:00+14:00",
        "2026-02-27T10:00:00-14:00",
    ],
)
def test_valid_iso_offset_boundaries_remain_supported(timestamp):
    from fraudguard.contracts.transaction import CanonicalTransaction
    from tests.v2_contract.test_transaction import sample

    direct = CanonicalTransaction.model_validate(sample(event_time=timestamp))
    adapted = adapter().adapt(payload(booking_time=timestamp), schema_id="synthetic-bank-v1")
    assert adapted.valid
    assert adapted.transaction.event_time == direct.event_time


def test_future_event_is_rejected_until_scheduled_event_contract_exists():
    result = adapter().adapt(
        payload(booking_time="2026-03-01T13:00:00Z"), schema_id="synthetic-bank-v1"
    )
    assert "FUTURE_EVENT_TIME" in {issue.code for issue in result.issues}


def test_optional_error_policy_is_enforced_for_missing_and_null():
    config = configuration()
    for mapping in config["mappings"]:
        if mapping["target"] == "device_token":
            mapping["missing_policy"] = "error"
    strict_adapter = adapter(config)
    missing = strict_adapter.adapt(payload(), schema_id="synthetic-bank-v1")
    null = strict_adapter.adapt(payload(device=None), schema_id="synthetic-bank-v1")
    assert not missing.valid and not null.valid
    assert ("MISSING_OPTIONAL", "ERROR") in {(i.code, i.severity) for i in missing.issues}
    assert ("NULL_OPTIONAL", "ERROR") in {(i.code, i.severity) for i in null.issues}


def test_config_snapshot_prevents_mutation_of_all_value_maps():
    config = GenericAdapterConfig.model_validate(configuration())
    instance = GenericAdapter(config, clock=lambda: _NOW)
    original_id = instance.config_id
    source = payload(ccy="SFR", channel="APP", state="BOOKED")
    expected = instance.adapt(source, schema_id=instance.schema_id).transaction
    config.currency_map["SFR"] = "USD"
    config.transaction_type_map["TRANSFER"] = "DEPOSIT"
    config.direction_map["OUT"] = "CREDIT"
    config.channel_map["APP"] = "WEB"
    config.status_map["BOOKED"] = "PENDING"
    copy = instance.config
    copy.currency_map["SFR"] = "USD"
    assert instance.adapt(source, schema_id=instance.schema_id).transaction == expected
    assert instance.config_id == original_id
    assert adapter(configuration()).config_id == original_id
    changed = configuration()
    changed["currency_map"]["SFR"] = "USD"
    assert adapter(changed).config_id != original_id


def test_trusted_clock_invalid_values_are_structured_but_runtime_error_propagates():
    from datetime import timedelta

    def overflow_clock():
        return datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    result = adapter(clock=overflow_clock).adapt(payload(), schema_id="synthetic-bank-v1")
    assert result.issues[0].code == "INVALID_TRUSTED_CLOCK"

    def failing_clock():
        raise RuntimeError("clock infrastructure failed")

    with pytest.raises(RuntimeError, match="clock infrastructure failed"):
        adapter(clock=failing_clock).adapt(payload(), schema_id="synthetic-bank-v1")
