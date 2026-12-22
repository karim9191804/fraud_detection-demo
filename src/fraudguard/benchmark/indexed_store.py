"""Disk-backed source-row feature store for bounded batch preparation."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from decimal import Decimal
from pathlib import Path

from fraudguard.benchmark.contracts import HEADERS, Value
from fraudguard.benchmark.scalable import FeatureRow


class IndexedFeatureStore:
    """One dataset/file per SQLite database; caller owns its local ignored path."""

    def __init__(self, path: Path, dataset_id: str, source_file_sha256: str) -> None:
        if (path.exists() or dataset_id not in HEADERS or len(source_file_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_file_sha256)):
            raise ValueError("Feature store needs a new path and verified source SHA-256")
        self.dataset_id = dataset_id
        self.source_file_sha256 = source_file_sha256
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS feature_row "
                         "(source_row INTEGER PRIMARY KEY, values_json TEXT NOT NULL)")

    def __enter__(self) -> "IndexedFeatureStore":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.commit()
        self._db.close()

    def add(self, item: FeatureRow) -> None:
        if (item.record.dataset_id != self.dataset_id
            or item.record.source_file_sha256 != self.source_file_sha256):
            raise ValueError("Feature store source provenance mismatch")
        values = [(name, "d" if isinstance(value, Decimal) else "s", str(value))
                  for name, value in item.values]
        try:
            self._db.execute("INSERT INTO feature_row VALUES (?, ?)",
                             (item.record.source_row, json.dumps(values,
                              ensure_ascii=False, separators=(",", ":"))))
        except sqlite3.IntegrityError as error:
            raise ValueError("Duplicate feature source row") from error

    def get(self, source_row: int) -> tuple[tuple[str, Value], ...]:
        row = self._db.execute("SELECT values_json FROM feature_row WHERE source_row=?",
                               (source_row,)).fetchone()
        if row is None:
            raise KeyError(f"Feature row {source_row} unavailable")
        return tuple((name, Decimal(value) if kind == "d" else value)
                     for name, kind, value in json.loads(row[0]))

    def iter_batches(self, source_rows: Iterable[int], *, batch_size: int = 1024
                     ) -> Iterator[tuple[tuple[int, tuple[tuple[str, Value], ...]], ...]]:
        if type(batch_size) is not int or not 1 <= batch_size <= 100000:
            raise ValueError("Invalid feature batch size")
        batch = []
        for source_row in source_rows:
            batch.append((source_row, self.get(source_row)))
            if len(batch) == batch_size:
                yield tuple(batch)
                batch.clear()
        if batch:
            yield tuple(batch)
