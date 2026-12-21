"""Dataset-specific rows with source time and explicit invalid-row exclusions."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import TypeAlias

from fraudguard.datasets.manifest import sha256_file

Value: TypeAlias = Decimal | str
TimeBin: TypeAlias = int | Decimal | str

HEADERS = {
    "paysim-v2": ("step", "type", "amount", "nameOrig", "oldbalanceOrg",
                  "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
                  "isFraud", "isFlaggedFraud"),
    "ulb-creditcard-v3": ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"),
    "ibm-aml-hi-small-v8": ("Timestamp", "From Bank", "Account", "To Bank", "Account",
                            "Amount Received", "Receiving Currency", "Amount Paid",
                            "Payment Currency", "Payment Format", "Is Laundering"),
}


def _money(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as error:
        raise ValueError("INVALID_NUMERIC") from error
    if not value.is_finite() or value < 0:
        raise ValueError("INVALID_NUMERIC")
    return value


@dataclass(frozen=True)
class BenchmarkRecord:
    dataset_id: str
    source_file_sha256: str
    source_row: int
    source_time: str
    time_bin: TimeBin
    label: int
    predictors: tuple[tuple[str, Value], ...]
    grouping_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.dataset_id not in HEADERS or type(self.source_row) is not int
            or self.source_row < 2 or type(self.label) is not int
            or self.label not in (0, 1)
            or len(self.source_file_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.source_file_sha256)
            or not self.source_time):
            raise ValueError("Invalid benchmark source identity or label")
        if (self.dataset_id == "paysim-v2" and
            (type(self.time_bin) is not int or self.time_bin < 1)) or (
            self.dataset_id == "ulb-creditcard-v3" and
            (not isinstance(self.time_bin, Decimal) or not self.time_bin.is_finite()
             or self.time_bin < 0)
        ) or (self.dataset_id == "ibm-aml-hi-small-v8" and
              (not isinstance(self.time_bin, str) or "T" not in self.time_bin)):
            raise ValueError("Invalid source time bin")
        names = tuple(name for name, _ in self.predictors)
        if (not names or len(set(names)) != len(names)
            or any(name in {"isFraud", "isFlaggedFraud", "Class", "Is Laundering"}
                   for name in names)):
            raise ValueError("Target or rule signal cannot enter predictors")
        if self.dataset_id == "ulb-creditcard-v3" and self.grouping_ids:
            raise ValueError("ULB account identity is unsupported")
        if self.dataset_id != "ulb-creditcard-v3" and len(self.grouping_ids) != 2:
            raise ValueError("Source grouping identities required")

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.dataset_id, self.source_file_sha256, self.source_row


@dataclass(frozen=True)
class ExcludedRow:
    dataset_id: str
    source_file_sha256: str
    source_row: int
    reason: str


def adapt_row(dataset_id: str, header: tuple[str, ...], row: tuple[str, ...],
              source_file_sha256: str, source_row: int) -> BenchmarkRecord:
    if dataset_id not in HEADERS or header != HEADERS[dataset_id]:
        raise ValueError("UNVERIFIED_DATASET_HEADER")
    if len(row) != len(header):
        raise ValueError("INVALID_COLUMN_COUNT")
    if len(source_file_sha256) != 64 or any(c not in "0123456789abcdef"
                                            for c in source_file_sha256) or source_row < 2:
        raise ValueError("INVALID_SOURCE_IDENTITY")
    label_text = row[-2] if dataset_id == "paysim-v2" else row[-1]
    if label_text not in {"0", "1"}:
        raise ValueError("INVALID_LABEL")
    if dataset_id == "paysim-v2":
        try:
            step = int(row[0])
        except ValueError as error:
            raise ValueError("INVALID_SOURCE_TIME") from error
        if step < 1 or str(step) != row[0]:
            raise ValueError("INVALID_SOURCE_TIME")
        if row[1] not in {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}:
            raise ValueError("INVALID_TRANSACTION_TYPE")
        if not row[3] or not row[6]:
            raise ValueError("MISSING_GROUPING_ID")
        predictors = (("amount", _money(row[2])), ("transaction_type", row[1]))
        grouping = (row[3], row[6])
        time_bin: TimeBin = step
    elif dataset_id == "ulb-creditcard-v3":
        time = _money(row[0])
        predictors = tuple((f"V{i}", _money_signed(row[i])) for i in range(1, 29))
        predictors += (("amount", _money(row[29])),)
        grouping = ()
        time_bin = time
    else:
        try:
            instant = datetime.strptime(row[0], "%Y/%m/%d %H:%M")
        except ValueError as error:
            raise ValueError("INVALID_SOURCE_TIME") from error
        if any(not row[index] for index in (1, 2, 3, 4, 6, 8, 9)):
            raise ValueError("MISSING_SOURCE_FIELD")
        predictors = (("amount_received", _money(row[5])),
                      ("receiving_currency", row[6]),
                      ("amount_paid", _money(row[7])),
                      ("payment_currency", row[8]), ("payment_format", row[9]))
        grouping = (f"{row[1]}:{row[2]}", f"{row[3]}:{row[4]}")
        time_bin = instant.isoformat(timespec="minutes")
    return BenchmarkRecord(dataset_id, source_file_sha256, source_row, row[0], time_bin,
                           int(label_text), predictors, grouping)


def _money_signed(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as error:
        raise ValueError("INVALID_NUMERIC") from error
    if not value.is_finite():
        raise ValueError("INVALID_NUMERIC")
    return value


def iter_adapt_rows(dataset_id: str, header: tuple[str, ...],
                    rows: Iterable[tuple[str, ...]], source_file_sha256: str) -> Iterator[
                        BenchmarkRecord | ExcludedRow
                    ]:
    if header != HEADERS.get(dataset_id):
        raise ValueError("UNVERIFIED_DATASET_HEADER")
    for number, row in enumerate(rows, start=2):
        try:
            yield adapt_row(dataset_id, header, row, source_file_sha256, number)
        except ValueError as error:
            yield ExcludedRow(dataset_id, source_file_sha256, number, str(error))


def adapt_rows(dataset_id: str, header: tuple[str, ...], rows: Iterable[tuple[str, ...]],
               source_file_sha256: str) -> tuple[tuple[BenchmarkRecord, ...],
                                                  tuple[ExcludedRow, ...]]:
    accepted = []
    excluded = []
    for result in iter_adapt_rows(dataset_id, header, rows, source_file_sha256):
        if isinstance(result, BenchmarkRecord):
            accepted.append(result)
        else:
            excluded.append(result)
    return tuple(accepted), tuple(excluded)


__all__ = ["BenchmarkRecord", "ExcludedRow", "HEADERS", "adapt_row", "adapt_rows",
           "iter_adapt_rows", "sha256_file"]
