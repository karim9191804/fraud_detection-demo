"""Canonical contract tests; all identifiers and values are synthetic."""

from datetime import UTC, datetime, timedelta, timezone, tzinfo
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraudguard.contracts.transaction import CanonicalTransaction, Direction, TransactionType


def sample(**changes):
    data = {
        "schema_version": "1",
        "bank_namespace": "test-bank",
        "transaction_id": "tx-1",
        "amount": Decimal("-12.3400"),
        "currency": "CHF",
        "direction": "DEBIT",
        "transaction_type": "TRANSFER",
        "event_time": datetime(2026, 3, 1, 10, tzinfo=UTC),
        "ingested_at": datetime(2026, 3, 1, 11, tzinfo=UTC),
        "source_account_token": "acct-1",
        "destination_account_token": "acct-2",
    }
    data.update(changes)
    return data


def reason(exc: ValidationError) -> set[str]:
    return {str(item["type"]) for item in exc.errors()}


def test_valid_transaction_is_exact_and_tenant_scoped():
    tx = CanonicalTransaction.model_validate(sample())
    assert tx.amount == Decimal("-12.3400")
    assert tx.scoped_transaction_id == ("test-bank", "tx-1")
    assert tx.scoped_source_account == ("test-bank", "acct-1")
    assert tx.payment_channel is None and tx.device_token is None
    assert tx.customer_token is None and tx.beneficiary_token is None


@pytest.mark.parametrize("field", ["transaction_id", "source_account_token", "bank_namespace"])
def test_identifiers_must_exist_and_be_nonblank(field):
    data = sample()
    del data[field]
    with pytest.raises(ValidationError):
        CanonicalTransaction.model_validate(data)
    for value in ("", "  ", " account ", 123):
        with pytest.raises(ValidationError):
            CanonicalTransaction.model_validate(sample(**{field: value}))


@pytest.mark.parametrize(
    "amount", [0, Decimal("NaN"), Decimal("Infinity"), float("inf"), True, "1e3", "abc"]
)
def test_invalid_amount_is_rejected(amount):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(amount=amount))
    assert "INVALID_AMOUNT" in reason(error.value)


@pytest.mark.parametrize("currency", ["chf", "CH", "CHF1", 12, "???”"])
def test_invalid_currency_is_rejected(currency):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(currency=currency))
    assert "INVALID_CURRENCY" in reason(error.value)


def test_supported_types_and_signed_directions():
    deposit = CanonicalTransaction.model_validate(
        sample(
            transaction_type="DEPOSIT",
            direction="CREDIT",
            amount=Decimal("1"),
            destination_account_token=None,
        )
    )
    assert deposit.direction is Direction.CREDIT
    refund = CanonicalTransaction.model_validate(
        sample(
            transaction_type="REFUND",
            direction="CREDIT",
            amount=Decimal("1"),
            original_transaction_id="prior-1",
            destination_account_token=None,
        )
    )
    assert refund.transaction_type is TransactionType.REFUND
    reversal = CanonicalTransaction.model_validate(
        sample(
            transaction_type="REVERSAL",
            original_transaction_id="prior-1",
            destination_account_token=None,
        )
    )
    assert reversal.amount < 0


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"direction": "CREDIT"}, "DIRECTION_MISMATCH"),
        ({"amount": Decimal("12")}, "DIRECTION_MISMATCH"),
        ({"destination_account_token": None}, "MISSING_DESTINATION"),
        (
            {"transaction_type": "REFUND", "direction": "CREDIT", "amount": Decimal("12")},
            "MISSING_ORIGINAL_TRANSACTION",
        ),
        ({"transaction_type": "REVERSAL"}, "MISSING_ORIGINAL_TRANSACTION"),
        ({"transaction_type": "UNRECOGNIZED"}, "literal_error"),
    ],
)
def test_conditional_and_unknown_type_failures(changes, expected):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(**changes))
    if expected == "literal_error":
        assert "enum" in reason(error.value)
    else:
        assert expected in reason(error.value)


@pytest.mark.parametrize("field", ["event_time", "ingested_at"])
def test_required_timestamps_must_be_aware(field):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(**{field: datetime(2026, 1, 1)}))
    assert "INVALID_TIMESTAMP" in reason(error.value)


def test_timestamp_normalization_and_delayed_arrival():
    tx = CanonicalTransaction.model_validate(sample(event_time="2026-03-01T11:00:00+01:00"))
    assert tx.event_time == datetime(2026, 3, 1, 10, tzinfo=UTC)
    assert tx.ingested_at > tx.event_time


def test_identical_event_and_ingestion_timestamps_are_representable():
    instant = datetime(2026, 3, 1, 10, tzinfo=UTC)
    tx = CanonicalTransaction.model_validate(sample(event_time=instant, ingested_at=instant))
    assert tx.event_time == tx.ingested_at


def test_availability_cannot_precede_ingestion():
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(
            sample(data_available_at=datetime(2026, 3, 1, 10, tzinfo=UTC))
        )
    assert "INVALID_AVAILABILITY_TIME" in reason(error.value)


def test_unsupported_version_and_invalid_timezone():
    for changes, code in [
        ({"schema_version": "2"}, "UNSUPPORTED_CONTRACT_VERSION"),
        ({"source_timezone": "not/a-zone"}, "INVALID_TIMEZONE"),
    ]:
        with pytest.raises(ValidationError) as error:
            CanonicalTransaction.model_validate(sample(**changes))
        assert code in reason(error.value)


@pytest.mark.parametrize(
    "field", ["isFraud", "confirmed_aml_case", "fraud_prob", "scores_precomputed"]
)
def test_labels_and_model_outputs_cannot_enter_raw_contract(field):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(**{field: 1}))
    assert "extra_forbidden" in reason(error.value)


def test_contract_exposes_json_schema():
    schema = CanonicalTransaction.model_json_schema()
    assert "transaction_id" in schema["properties"]
    assert schema["additionalProperties"] is False


def test_direct_validation_message_hides_sensitive_input():
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(source_account_token="secret-customer-value "))
    assert "secret-customer-value" not in str(error.value)


@pytest.mark.parametrize("raw", ["-1e3", "-1_000", " -12.34 ", "-" + "1" * 65, "-1.1234567890123"])
def test_direct_contract_rejects_unsupported_money_format_or_precision(raw):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(amount=raw))
    assert "INVALID_AMOUNT" in reason(error.value)


def test_direct_contract_preserves_decimal_precision_without_rounding():
    tx = CanonicalTransaction.model_validate(sample(amount="-12.3400"))
    assert str(tx.amount) == "-12.3400"


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-03-01",
        "0001-01-01T00:00:00+01:00",
        "9999-12-31T23:59:59-01:00",
        "2026-03-01T11:00:00+15:00",
    ],
)
def test_direct_contract_rejects_incomplete_or_unsafe_timestamp(timestamp):
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(event_time=timestamp))
    assert "INVALID_TIMESTAMP" in reason(error.value)


def test_direct_datetime_overflow_and_future_event_are_predictable():
    boundary = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(sample(event_time=boundary))
    assert "INVALID_TIMESTAMP" in reason(error.value)
    with pytest.raises(ValidationError) as future:
        CanonicalTransaction.model_validate(sample(event_time=datetime(2026, 3, 1, 12, tzinfo=UTC)))
    assert "FUTURE_EVENT_TIME" in reason(future.value)


def test_invalid_tzinfo_conversion_returns_validation_error():
    class InvalidZone(tzinfo):
        def utcoffset(self, dt):
            raise OverflowError("sensitive timezone details")

        def dst(self, dt):
            return None

    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(
            sample(event_time=datetime(2026, 1, 1, tzinfo=InvalidZone()))
        )
    assert "INVALID_TIMESTAMP" in reason(error.value)
    assert "sensitive timezone details" not in str(error.value)


def test_effective_availability_uses_trusted_ingestion_when_optional_time_absent():
    tx = CanonicalTransaction.model_validate(sample())
    assert tx.effective_available_at == tx.ingested_at
    available = datetime(2026, 3, 1, 12, tzinfo=UTC)
    later = CanonicalTransaction.model_validate(sample(data_available_at=available))
    assert later.effective_available_at == available


def test_incoming_transfer_is_explicitly_unsupported_in_contract_v1():
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(
            sample(direction="CREDIT", amount="12.34", destination_account_token="acct-2")
        )
    assert "DIRECTION_MISMATCH" in reason(error.value)
