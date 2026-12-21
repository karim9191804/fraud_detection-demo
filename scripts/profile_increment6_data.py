"""Stream approved Kaggle CSVs into aggregate, locally generated profile JSON.

No raw rows are emitted. Duplicate SHA-256 keys live in ignored local SQLite.
"""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from fraudguard.datasets.manifest import sha256_file

SCHEMAS = {
    "paysim-v2": {
        "header": (
            "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
        ),
        "label": 9, "amount": (2,), "time": 0, "kind": 1, "currency": (),
    },
    "ulb-creditcard-v3": {
        "header": ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"),
        "label": 30, "amount": (29,), "time": 0, "kind": None, "currency": (),
    },
    "ibm-aml-hi-small-v8": {
        "header": (
            "Timestamp", "From Bank", "Account", "To Bank", "Account",
            "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
            "Payment Format", "Is Laundering",
        ),
        "label": 10, "amount": (5, 7), "time": 0, "kind": 9, "currency": (6, 8),
    },
}


def _time_bin(dataset: str, text: str) -> tuple[int | str, int | float | str]:
    if dataset == "paysim-v2":
        step = int(text)
        if str(step) != text or step < 1:
            raise ValueError("Invalid PaySim relative step")
        return step, step
    if dataset == "ulb-creditcard-v3":
        value = float(text)
        if not 0 <= value < float("inf"):
            raise ValueError("Invalid ULB relative seconds")
        return int(value // 3600), value
    instant = datetime.strptime(text, "%Y/%m/%d %H:%M")
    return instant.date().isoformat(), instant.isoformat()


def profile(dataset: str, path: Path, output: Path) -> dict:
    schema = SCHEMAS[dataset]
    if not path.is_file():
        raise FileNotFoundError(path)
    result = {
        "dataset_id": dataset, "file_name": path.name, "file_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path), "header_status": "UNVERIFIED", "rows": 0,
        "label_counts": Counter(), "null_counts_by_position": Counter(),
        "invalid_amount_rows": 0, "invalid_time_rows": 0,
        "invalid_label_rows": 0, "duplicate_identical_rows": 0,
        "time_bins": {}, "kind_counts": Counter(), "currency_counts": Counter(),
        "time_min": None, "time_max": None,
        "source_order_decreases": 0,
        "source_sample_disclosure": "NONE_AGGREGATES_ONLY",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    sqlite_path = output.with_suffix(".dedup.sqlite")
    connection = sqlite3.connect(sqlite_path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("DROP TABLE IF EXISTS seen")
    connection.execute("CREATE TABLE IF NOT EXISTS seen (digest BLOB PRIMARY KEY)")
    pending = []
    previous_time = None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = tuple(next(reader))
            if header != schema["header"]:
                raise ValueError(f"Unexpected source header: {header!r}")
            result["header_status"] = "MATCHED_EXACT_BYTES"
            result["header"] = header
            for row in reader:
                result["rows"] += 1
                if len(row) != len(header):
                    raise ValueError(f"Wrong column count at row {result['rows'] + 1}")
                for position, value in enumerate(row):
                    if value == "":
                        result["null_counts_by_position"][str(position)] += 1
                label = row[schema["label"]]
                if label not in {"0", "1"}:
                    result["invalid_label_rows"] += 1
                else:
                    result["label_counts"][label] += 1
                time_valid = False
                try:
                    bucket, value = _time_bin(dataset, row[schema["time"]])
                    key = str(bucket)
                    time_valid = True
                    result["time_min"] = (value if result["time_min"] is None
                                          else min(result["time_min"], value))
                    result["time_max"] = (value if result["time_max"] is None
                                          else max(result["time_max"], value))
                    if previous_time is not None and value < previous_time:
                        result["source_order_decreases"] += 1
                    previous_time = value
                except (ValueError, OverflowError):
                    result["invalid_time_rows"] += 1
                amount_valid = True
                for index in schema["amount"]:
                    try:
                        amount = Decimal(row[index])
                        if not amount.is_finite() or amount < 0:
                            raise ValueError
                    except (InvalidOperation, ValueError):
                        result["invalid_amount_rows"] += 1
                        amount_valid = False
                        break
                if time_valid:
                    counts = result["time_bins"].setdefault(key, {
                        "rows": 0, "source_positive": 0, "source_negative": 0,
                        "invalid_label": 0, "invalid_amount": 0,
                        "eligible_positive": 0, "eligible_negative": 0,
                    })
                    counts["rows"] += 1
                    if label == "1":
                        counts["source_positive"] += 1
                    elif label == "0":
                        counts["source_negative"] += 1
                    else:
                        counts["invalid_label"] += 1
                    if not amount_valid:
                        counts["invalid_amount"] += 1
                    if amount_valid and label == "1":
                        counts["eligible_positive"] += 1
                    elif amount_valid and label == "0":
                        counts["eligible_negative"] += 1
                if schema["kind"] is not None:
                    result["kind_counts"][row[schema["kind"]]] += 1
                for index in schema["currency"]:
                    result["currency_counts"][row[index]] += 1
                pending.append((hashlib.sha256(json.dumps(
                    row, separators=(",", ":")
                ).encode("utf-8")).digest(),))
                if len(pending) >= 10000:
                    before = connection.total_changes
                    connection.executemany("INSERT OR IGNORE INTO seen VALUES (?)", pending)
                    result["duplicate_identical_rows"] += len(pending) - (
                        connection.total_changes - before
                    )
                    pending.clear()
            if pending:
                before = connection.total_changes
                connection.executemany("INSERT OR IGNORE INTO seen VALUES (?)", pending)
                result["duplicate_identical_rows"] += len(pending) - (
                    connection.total_changes - before
                )
        result["label_counts"] = dict(result["label_counts"])
        result["null_counts_by_position"] = dict(result["null_counts_by_position"])
        result["kind_counts"] = dict(result["kind_counts"])
        result["currency_counts"] = dict(result["currency_counts"])
        output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SCHEMAS))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    item = profile(args.dataset, args.source, args.output)
    print(json.dumps({key: item[key] for key in (
        "dataset_id", "file_bytes", "file_sha256", "rows", "label_counts",
        "duplicate_identical_rows", "invalid_amount_rows", "invalid_time_rows",
    )}, sort_keys=True))
