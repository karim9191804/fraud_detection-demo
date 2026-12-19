"""Canonical contract tests; all identifiers and values are synthetic."""

from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraudguard.contracts.transaction import CanonicalTransaction, Direction, TransactionType


def sample(**changes):
    data = {
        "schema_version": "1", "bank_namespace": "test-bank", "transaction_id": "tx-1",
        "amount": Decimal("-12.3400"), "currency": "CHF", "direction": "DEBIT",
        "transaction_type": "TRANSFER", "event_time": datetime(2026, 3, 1, 10, tzinfo=timezone.utc),
        "ingested_at": datetime(2026, 3, 1, 11, tzinfo=timezone.utc),
        "source_account_token": "acct-1", "destination_account_token": "acct-2",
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


@pytest.mark.parametrize("amount", [0, Decimal("NaN"), Decimal("Infinity"), float("inf"), True, "1e3", "abc"])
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
        sample(transaction_type="DEPOSIT", direction="CREDIT", amount=Decimal("1"),
               destination_account_token=None)
    )
    assert deposit.direction is Direction.CREDIT
    refund = CanonicalTransaction.model_validate(
        sample(transaction_type="REFUND", direction="CREDIT", amount=Decimal("1"),
               original_transaction_id="prior-1", destination_account_token=None)
    )
    assert refund.transaction_type is TransactionType.REFUND
    reversal = CanonicalTransaction.model_validate(
        sample(transaction_type="REVERSAL", original_transaction_id="prior-1",
               destination_account_token=None)
    )
    assert reversal.amount < 0


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"direction": "CREDIT"}, "DIRECTION_MISMATCH"),
        ({"amount": Decimal("12")}, "DIRECTION_MISMATCH"),
        ({"destination_account_token": None}, "MISSING_DESTINATION"),
        ({"transaction_type": "REFUND", "direction": "CREDIT", "amount": Decimal("12")},
         "MISSING_ORIGINAL_TRANSACTION"),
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
    tx = CanonicalTransaction.model_validate(
        sample(event_time="2026-03-01T11:00:00+01:00")
    )
    assert tx.event_time == datetime(2026, 3, 1, 10, tzinfo=timezone.utc)
    assert tx.ingested_at > tx.event_time


def test_identical_event_and_ingestion_timestamps_are_representable():
    instant = datetime(2026, 3, 1, 10, tzinfo=timezone.utc)
    tx = CanonicalTransaction.model_validate(sample(event_time=instant, ingested_at=instant))
    assert tx.event_time == tx.ingested_at


def test_availability_cannot_precede_ingestion():
    with pytest.raises(ValidationError) as error:
        CanonicalTransaction.model_validate(
            sample(data_available_at=datetime(2026, 3, 1, 10, tzinfo=timezone.utc))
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


@pytest.mark.parametrize("field", ["isFraud", "confirmed_aml_case", "fraud_prob", "scores_precomputed"])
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
