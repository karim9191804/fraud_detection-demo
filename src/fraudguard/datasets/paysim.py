"""Restricted PaySim adapter: preserve relative time and unknown currency."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

FIELDS = frozenset({
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
})
TYPES = frozenset({"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"})


@dataclass(frozen=True)
class PaySimRestrictedObservation:
    dataset_id: str
    source_file_sha256: str
    row_number: int
    step: int
    transaction_type: str
    amount: Decimal
    origin_id: str
    destination_id: str
    # No absolute event time, currency, trusted availability or bank posting is inferred.

    @property
    def scoped_id(self) -> tuple[str, str, int]:
        return self.dataset_id, self.source_file_sha256, self.row_number


@dataclass(frozen=True)
class PaySimRestrictedRecord:
    observation: PaySimRestrictedObservation
    source_fraud_label: bool
    source_rule_flag: bool

    @property
    def scoped_id(self) -> tuple[str, str, int]:
        return self.observation.scoped_id


def _amount(value: str) -> Decimal:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("Amount must be exact decimal text")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid amount") from error
    if not amount.is_finite() or amount < 0:
        raise ValueError("Amount must be nonnegative and finite")
    return amount


def adapt_paysim_row(row: Mapping[str, str], *, dataset_id: str,
                     source_file_sha256: str, row_number: int) -> PaySimRestrictedRecord:
    if set(row) != FIELDS:
        raise ValueError("PaySim source header differs from versioned mapping")
    if not dataset_id or dataset_id != dataset_id.strip():
        raise ValueError("Dataset namespace required")
    if len(source_file_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in source_file_sha256
    ) or type(row_number) is not int or row_number < 2:
        raise ValueError("Measured source file identity and CSV row number required")
    try:
        step = int(row["step"])
    except (ValueError, TypeError) as error:
        raise ValueError("Invalid relative step") from error
    if str(step) != row["step"] or step < 1:
        raise ValueError("Relative step must be a positive integer")
    if type(row["type"]) is not str:
        raise ValueError("Invalid PaySim transaction type")
    kind = row["type"].replace("-", "_")
    if kind not in TYPES:
        raise ValueError("Unknown PaySim transaction type")
    if any(not row[key] or row[key] != row[key].strip()
           for key in ("nameOrig", "nameDest")):
        raise ValueError("Source account identifiers required")
    if row["isFraud"] not in {"0", "1"} or row["isFlaggedFraud"] not in {"0", "1"}:
        raise ValueError("Expected binary source labels")
    for key in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        _amount(row[key])
    observation = PaySimRestrictedObservation(
        dataset_id, source_file_sha256, row_number, step, kind, _amount(row["amount"]),
        row["nameOrig"], row["nameDest"],
    )
    return PaySimRestrictedRecord(observation, row["isFraud"] == "1",
                                  row["isFlaggedFraud"] == "1")


def adapt_paysim_rows(rows: tuple[tuple[int, Mapping[str, str]], ...], *, dataset_id: str,
                      source_file_sha256: str) -> tuple[PaySimRestrictedRecord, ...]:
    numbers = [number for number, _ in rows]
    if len(numbers) != len(set(numbers)) or numbers != sorted(numbers):
        raise ValueError("Duplicate or unordered source row numbers")
    result = tuple(adapt_paysim_row(row, dataset_id=dataset_id,
                                   source_file_sha256=source_file_sha256,
                                   row_number=number) for number, row in rows)
    if [item.observation.step for item in result] != sorted(
        item.observation.step for item in result
    ):
        raise ValueError("PaySim relative time moves backward in source order")
    # An exact repeated row has no publisher event ID to prove independent identity.
    payloads = [tuple(row[field] for field in sorted(FIELDS)) for _, row in rows]
    if len(payloads) != len(set(payloads)):
        raise ValueError("Duplicate indistinguishable PaySim source rows")
    return result
