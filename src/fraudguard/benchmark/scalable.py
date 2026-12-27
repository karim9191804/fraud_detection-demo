"""Source-time benchmark feature stream with disk-backed history and external ordering."""

import heapq
import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from fraudguard.benchmark.contracts import BenchmarkRecord, ExcludedRow, Value
from fraudguard.benchmark.features import REGISTRY


@dataclass(frozen=True)
class ScalableFeatureConfig:
    dataset_id: str
    source_file_sha256: str
    sort_chunk_rows: int = 4096
    max_open_runs: int = 16
    source_is_ordered: bool = False
    feature_set_id: str = "baseline-v1"

    def __post_init__(self) -> None:
        if (self.dataset_id not in {"paysim-v2", "ulb-creditcard-v3", "ibm-aml-hi-small-v8"}
            or len(self.source_file_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.source_file_sha256)
            or type(self.sort_chunk_rows) is not int or not 1 <= self.sort_chunk_rows <= 100000
            or type(self.max_open_runs) is not int or not 2 <= self.max_open_runs <= 32
            or type(self.source_is_ordered) is not bool
            or type(self.feature_set_id) is not str
            or self.feature_set_id not in {"baseline-v1", "paysim-quality-v2"}
            or (self.feature_set_id == "paysim-quality-v2"
                and self.dataset_id != "paysim-v2")):
            raise ValueError("Invalid scalable benchmark configuration")


@dataclass(frozen=True)
class FeatureRow:
    record: BenchmarkRecord
    values: tuple[tuple[str, Value], ...]

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.record.identity


def _key(record: BenchmarkRecord) -> tuple[object, int]:
    return record.time_bin, record.source_row


def _encode(record: BenchmarkRecord) -> str:
    payload = {
        "dataset_id": record.dataset_id,
        "source_file_sha256": record.source_file_sha256,
        "source_row": record.source_row,
        "source_time": record.source_time,
        "time_bin": str(record.time_bin),
        "label": record.label,
        "predictors": [(name, "d" if isinstance(value, Decimal) else "s", str(value))
                       for name, value in record.predictors],
        "grouping_ids": record.grouping_ids,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _decode(line: str) -> BenchmarkRecord:
    item = json.loads(line)
    dataset_id = item["dataset_id"]
    raw_bin = item["time_bin"]
    time_bin = (int(raw_bin) if dataset_id == "paysim-v2" else
                Decimal(raw_bin) if dataset_id == "ulb-creditcard-v3" else raw_bin)
    predictors = tuple((name, Decimal(value) if kind == "d" else value)
                       for name, kind, value in item["predictors"])
    return BenchmarkRecord(dataset_id, item["source_file_sha256"], item["source_row"],
                           item["source_time"], time_bin, item["label"], predictors,
                           tuple(item["grouping_ids"]))


def _write_run(path: Path, records: Iterable[BenchmarkRecord]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(_encode(record) + "\n")


def _merge_runs(paths: list[Path]) -> Iterator[BenchmarkRecord]:
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open(encoding="utf-8")) for path in paths]
        yield from heapq.merge(
            *((_decode(line) for line in stream) for stream in streams), key=_key,
        )


def _chronological(records: Iterable[BenchmarkRecord], config: ScalableFeatureConfig,
                   work: Path) -> Iterator[BenchmarkRecord]:
    if config.source_is_ordered:
        yield from records
        return
    runs: list[Path] = []
    batch: list[BenchmarkRecord] = []
    for record in records:
        batch.append(record)
        if len(batch) == config.sort_chunk_rows:
            path = work / f"run-{len(runs):08d}.jsonl"
            _write_run(path, sorted(batch, key=_key))
            runs.append(path)
            batch.clear()
    if not runs:
        yield from sorted(batch, key=_key)
        return
    if batch:
        path = work / f"run-{len(runs):08d}.jsonl"
        _write_run(path, sorted(batch, key=_key))
        runs.append(path)
    pass_number = 0
    while len(runs) > config.max_open_runs:
        merged: list[Path] = []
        for position in range(0, len(runs), config.max_open_runs):
            group = runs[position:position + config.max_open_runs]
            if len(group) == 1:
                merged.append(group[0])
                continue
            path = work / f"merge-{pass_number:04d}-{position:08d}.jsonl"
            _write_run(path, _merge_runs(group))
            merged.append(path)
            for old in group:
                old.unlink()
        runs = merged
        pass_number += 1
    yield from _merge_runs(runs)


def _count(db: sqlite3.Connection, role: str, entity: str) -> int:
    row = db.execute("SELECT n FROM entity_count WHERE role=? AND entity=?",
                     (role, entity)).fetchone()
    return 0 if row is None else int(row[0])


def _commit_bin(db: sqlite3.Connection, origin: Counter[str],
                destination: Counter[str]) -> None:
    for role, changes in (("origin", origin), ("destination", destination)):
        db.executemany(
            "INSERT INTO entity_count(role, entity, n) VALUES (?, ?, ?) "
            "ON CONFLICT(role, entity) DO UPDATE SET n=n+excluded.n",
            ((role, entity, n) for entity, n in changes.items()),
        )
    origin.clear()
    destination.clear()


def _iter_baseline_feature_rows(
    entries: Iterable[BenchmarkRecord | ExcludedRow],
    config: ScalableFeatureConfig,
    *,
    on_excluded: Callable[[ExcludedRow], None] | None = None,
    temp_directory: Path | None = None,
) -> Iterator[FeatureRow]:
    """Emit one row at a time; state advances only after a complete source-time bin."""
    expected_names = tuple(spec.feature_id for spec in REGISTRY
                           if spec.dataset_id == config.dataset_id)
    with TemporaryDirectory(dir=temp_directory) as temporary:
        work = Path(temporary)
        db = sqlite3.connect(work / "history.sqlite3")
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("CREATE TABLE entity_count (role TEXT, entity TEXT, n INTEGER, "
                       "PRIMARY KEY (role, entity))")
            db.execute("CREATE TABLE input_row (source_row INTEGER PRIMARY KEY, "
                       "disposition TEXT NOT NULL)")
            db.execute("CREATE TABLE seen_row (source_row INTEGER PRIMARY KEY)")

            def accepted() -> Iterator[BenchmarkRecord]:
                for entry in entries:
                    if (entry.dataset_id != config.dataset_id
                        or entry.source_file_sha256 != config.source_file_sha256):
                        raise ValueError("Mixed dataset or source-file identity")
                    disposition = ("excluded" if isinstance(entry, ExcludedRow)
                                   else "accepted")
                    if isinstance(entry, ExcludedRow):
                        if on_excluded is None:
                            raise ValueError("Invalid rows require an explicit exclusion sink")
                        if entry.source_row < 2 or not entry.reason:
                            raise ValueError("Invalid exclusion provenance")
                    try:
                        db.execute("INSERT INTO input_row VALUES (?, ?)",
                                   (entry.source_row, disposition))
                    except sqlite3.IntegrityError as error:
                        previous = db.execute(
                            "SELECT disposition FROM input_row WHERE source_row=?",
                            (entry.source_row,),
                        ).fetchone()[0]
                        if previous != disposition:
                            raise ValueError(
                                "Accepted row contradicts excluded source row"
                            ) from error
                        raise ValueError(f"Duplicate {disposition} source row") from error
                    if disposition == "excluded":
                        on_excluded(entry)
                    else:
                        yield entry

            current_bin = None
            last_key: tuple[object, int] | None = None
            origin: Counter[str] = Counter()
            destination: Counter[str] = Counter()
            processed = 0
            for record in _chronological(accepted(), config, work):
                key = _key(record)
                if last_key is not None and key < last_key:
                    raise ValueError("Source observations are not chronologically ordered")
                last_key = key
                if current_bin is not None and record.time_bin != current_bin:
                    _commit_bin(db, origin, destination)
                current_bin = record.time_bin
                try:
                    db.execute("INSERT INTO seen_row VALUES (?)", (record.source_row,))
                except sqlite3.IntegrityError as error:
                    raise ValueError("Duplicate accepted source row") from error
                values = dict(record.predictors)
                if record.dataset_id == "paysim-v2":
                    values["prior_origin_count"] = Decimal(
                        _count(db, "origin", record.grouping_ids[0])
                    )
                    values["prior_destination_count"] = Decimal(
                        _count(db, "destination", record.grouping_ids[1])
                    )
                elif record.dataset_id == "ibm-aml-hi-small-v8":
                    values["prior_sender_count"] = Decimal(
                        _count(db, "origin", record.grouping_ids[0])
                    )
                    values["prior_receiver_count"] = Decimal(
                        _count(db, "destination", record.grouping_ids[1])
                    )
                if set(values) != set(expected_names):
                    raise ValueError("FeatureSet mismatch")
                yield FeatureRow(record, tuple((name, values[name]) for name in expected_names))
                if record.grouping_ids:
                    origin[record.grouping_ids[0]] += 1
                    destination[record.grouping_ids[1]] += 1
                processed += 1
                if processed % 8192 == 0:
                    db.commit()
            _commit_bin(db, origin, destination)
            db.commit()
        finally:
            db.close()


def iter_feature_rows(
    entries: Iterable[BenchmarkRecord | ExcludedRow],
    config: ScalableFeatureConfig,
    *,
    on_excluded: Callable[[ExcludedRow], None] | None = None,
    temp_directory: Path | None = None,
) -> Iterator[FeatureRow]:
    """Versioned source-time feature stream; the approved baseline remains v1."""
    baseline = _iter_baseline_feature_rows(
        entries, config, on_excluded=on_excluded, temp_directory=temp_directory,
    )
    with ExitStack() as stack:
        stack.callback(baseline.close)
        if config.feature_set_id == "baseline-v1":
            yield from baseline
        else:
            from fraudguard.benchmark.paysim_quality import iter_quality_feature_rows

            yield from iter_quality_feature_rows(baseline, temp_directory=temp_directory)
