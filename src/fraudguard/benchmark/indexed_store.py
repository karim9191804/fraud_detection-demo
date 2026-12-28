"""Disk-backed source-row feature store for bounded batch preparation."""

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TypeAlias

from fraudguard.benchmark.contracts import HEADERS, ExcludedRow, Value
from fraudguard.benchmark.scalable import (
    FeatureRow,
    ScalableFeatureConfig,
    iter_feature_rows,
)

Bucket: TypeAlias = int | str


@dataclass(frozen=True)
class ClassSupport:
    positive: int
    negative: int

    def __post_init__(self) -> None:
        if (type(self.positive) is not int or type(self.negative) is not int
            or self.positive < 0 or self.negative < 0):
            raise ValueError("Invalid source class support")

    @property
    def total(self) -> int:
        return self.positive + self.negative

    @property
    def has_both_classes(self) -> bool:
        return self.positive > 0 and self.negative > 0


@dataclass(frozen=True)
class BucketSupport:
    bucket: Bucket
    classes: ClassSupport


def _bucket(dataset_id: str, time_bin: int | Decimal | str) -> Bucket:
    if dataset_id == "ulb-creditcard-v3":
        return int(time_bin // 3600)
    if dataset_id == "ibm-aml-hi-small-v8":
        return str(time_bin)[:10]
    return int(time_bin)


@dataclass(frozen=True)
class IngestReceipt:
    dataset_id: str
    source_file_sha256: str
    accepted_rows: int
    excluded_rows: int
    expected_source_rows: int
    record_fingerprint: str
    exclusion_fingerprint: str
    completed: bool = True
    feature_set_id: str = "baseline-v1"


def _update_fingerprint(digest, value: tuple, *, first: bool) -> None:
    if not first:
        digest.update(b",")
    digest.update(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             default=str).encode("utf-8"))


def fingerprint_exclusions(exclusions: Iterable[ExcludedRow]) -> str:
    """Fingerprint the manifest's source-row-sorted exclusion identity and reason."""
    digest = hashlib.sha256(b"[")
    for index, item in enumerate(sorted(exclusions, key=lambda row: row.source_row)):
        _update_fingerprint(digest, (item.dataset_id, item.source_file_sha256,
                                     item.source_row, item.reason), first=index == 0)
    digest.update(b"]")
    return digest.hexdigest()


class IndexedFeatureStore:
    """One dataset/file per SQLite database; caller owns its local ignored path."""

    def __init__(self, path: Path, dataset_id: str, source_file_sha256: str) -> None:
        if (path.exists() or dataset_id not in HEADERS or len(source_file_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_file_sha256)):
            raise ValueError("Feature store needs a new path and verified source SHA-256")
        self.dataset_id = dataset_id
        self.source_file_sha256 = source_file_sha256
        self.path = path
        self._validated = False
        self._failed = False
        self._closed = False
        self._read_only = False
        self._receipt: IngestReceipt | None = None
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS feature_row "
                         "(source_row INTEGER PRIMARY KEY, values_json TEXT NOT NULL)")
        self._db.execute("CREATE TABLE exclusion_row "
                         "(source_row INTEGER PRIMARY KEY, reason TEXT NOT NULL)")
        self._db.execute("CREATE TABLE source_provenance "
                         "(dataset_id TEXT NOT NULL, source_sha256 TEXT NOT NULL)")
        self._db.execute("CREATE TABLE feature_schema (feature_set_id TEXT NOT NULL)")
        self._db.execute("CREATE TABLE record_meta ("
                         "source_row INTEGER PRIMARY KEY, source_bin TEXT NOT NULL, "
                         "bucket, label INTEGER NOT NULL, origin TEXT, destination TEXT, "
                         "ingest_order INTEGER NOT NULL UNIQUE)")
        self._db.execute("CREATE INDEX record_bucket ON record_meta(bucket, ingest_order)")
        self._db.execute("INSERT INTO source_provenance VALUES (?, ?)",
                         (dataset_id, source_file_sha256))

    @classmethod
    def _open_readonly_unchecked(cls, path: Path, receipt: IngestReceipt) -> "IndexedFeatureStore":
        """Construct a read-only handle after external artifact verification."""
        store = cls.__new__(cls)
        store.dataset_id = receipt.dataset_id
        store.source_file_sha256 = receipt.source_file_sha256
        store.path = path
        store._validated = True
        store._failed = False
        store._closed = False
        store._read_only = True
        store._receipt = receipt
        store._db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                    uri=True)
        store._db.execute("PRAGMA query_only=ON")
        return store

    def __enter__(self) -> "IndexedFeatureStore":
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        if _type is not None:
            self._failed = True
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        if self._read_only:
            self._db.close()
            self._closed = True
            return
        if self._validated and not self._failed:
            self._db.commit()
        else:
            self._db.rollback()
        self._db.close()
        self._closed = True
        if not self._validated or self._failed:
            self.path.unlink(missing_ok=True)

    @property
    def receipt(self) -> IngestReceipt:
        if self._receipt is None or self._failed:
            raise RuntimeError("Feature store has no completed validated source stream")
        return self._receipt

    def add(self, item: FeatureRow) -> None:
        if self._closed or self._failed or self._validated:
            raise RuntimeError("Feature store is not accepting rows")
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

    def ingest(self, entries: Iterable, config: ScalableFeatureConfig, *,
               expected_source_rows: int,
               on_excluded=None, on_feature=None,
               temp_directory: Path | None = None) -> IngestReceipt:
        """Publish only after complete consumption and contiguous source-row validation."""
        if (self._closed or self._failed or self._validated
            or config.dataset_id != self.dataset_id
            or config.source_file_sha256 != self.source_file_sha256
            or type(expected_source_rows) is not int or expected_source_rows < 1):
            raise ValueError("Invalid source stream publication request")

        def record_exclusion(item: ExcludedRow) -> None:
            self._db.execute("INSERT INTO exclusion_row VALUES (?, ?)",
                             (item.source_row, item.reason))
            if on_excluded is not None:
                on_excluded(item)

        digest = hashlib.sha256(b"[")
        accepted = 0
        try:
            with closing(iter_feature_rows(entries, config,
                                           on_excluded=record_exclusion,
                                           temp_directory=temp_directory)) as stream:
                for item in stream:
                    self.add(item)
                    if on_feature is not None:
                        on_feature(item)
                    record = item.record
                    self._db.execute(
                        "INSERT INTO record_meta VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (record.source_row, str(record.time_bin),
                         _bucket(record.dataset_id, record.time_bin), record.label,
                         record.grouping_ids[0] if record.grouping_ids else None,
                         record.grouping_ids[1] if record.grouping_ids else None,
                         accepted),
                    )
                    _update_fingerprint(digest, (record.identity, str(record.time_bin),
                                                 record.label), first=accepted == 0)
                    accepted += 1
            digest.update(b"]")
            total, first_row, last_row = self._db.execute(
                "SELECT COUNT(*), MIN(source_row), MAX(source_row) FROM ("
                "SELECT source_row FROM feature_row UNION ALL "
                "SELECT source_row FROM exclusion_row)"
            ).fetchone()
            if (total != expected_source_rows or first_row != 2
                or last_row != expected_source_rows + 1):
                raise ValueError("Incomplete or noncontiguous source stream")
            exclusion_digest = hashlib.sha256(b"[")
            excluded = 0
            for row, reason in self._db.execute(
                "SELECT source_row, reason FROM exclusion_row ORDER BY source_row"
            ):
                _update_fingerprint(
                    exclusion_digest,
                    (self.dataset_id, self.source_file_sha256, row, reason),
                    first=excluded == 0,
                )
                excluded += 1
            exclusion_digest.update(b"]")
            receipt = IngestReceipt(
                self.dataset_id, self.source_file_sha256, accepted, excluded,
                expected_source_rows, digest.hexdigest(),
                exclusion_digest.hexdigest(), feature_set_id=config.feature_set_id,
            )
            self._db.execute("INSERT INTO feature_schema VALUES (?)",
                             (config.feature_set_id,))
            self._db.commit()
            self._validated = True
            self._receipt = receipt
            return receipt
        except Exception:
            self._failed = True
            raise

    def get(self, source_row: int) -> tuple[tuple[str, Value], ...]:
        row = self._db.execute("SELECT values_json FROM feature_row WHERE source_row=?",
                               (source_row,)).fetchone()
        if row is None:
            raise KeyError(f"Feature row {source_row} unavailable")
        return tuple((name, Decimal(value) if kind == "d" else value)
                     for name, kind, value in json.loads(row[0]))

    def bucket_support(self) -> tuple[BucketSupport, ...]:
        _ = self.receipt
        return tuple(BucketSupport(bucket, ClassSupport(int(positive),
                                                       int(total - positive)))
                     for bucket, total, positive in self._db.execute(
                         "SELECT bucket, COUNT(*), SUM(label) FROM record_meta "
                         "GROUP BY bucket ORDER BY bucket"
                     ))

    def iter_bucket_rows(self, first: Bucket, last: Bucket) -> Iterator[int]:
        _ = self.receipt
        for (source_row,) in self._db.execute(
            "SELECT source_row FROM record_meta WHERE bucket BETWEEN ? AND ? "
            "ORDER BY ingest_order", (first, last),
        ):
            yield int(source_row)

    def label_for_row(self, source_row: int) -> int:
        _ = self.receipt
        row = self._db.execute("SELECT label FROM record_meta WHERE source_row=?",
                               (source_row,)).fetchone()
        if row is None:
            raise KeyError("Unvalidated source label")
        return int(row[0])

    def exclusion_counts(self) -> dict[str, int]:
        _ = self.receipt
        return {reason: int(count) for reason, count in self._db.execute(
            "SELECT reason, COUNT(*) FROM exclusion_row GROUP BY reason ORDER BY reason"
        )}

    def iter_bucket_metadata(self, first: Bucket, last: Bucket) -> Iterator[
        tuple[int, int | Decimal | str, int, tuple[str, ...]]
    ]:
        _ = self.receipt
        for row, source_bin, label, origin, destination in self._db.execute(
            "SELECT source_row, source_bin, label, origin, destination FROM record_meta "
            "WHERE bucket BETWEEN ? AND ? ORDER BY ingest_order", (first, last),
        ):
            time_bin = (int(source_bin) if self.dataset_id == "paysim-v2" else
                        Decimal(source_bin) if self.dataset_id == "ulb-creditcard-v3"
                        else source_bin)
            grouping = (origin, destination) if origin is not None else ()
            yield int(row), time_bin, int(label), grouping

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
