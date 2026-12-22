"""Relative-time public benchmark partitions; never a bank-grade as-of protocol."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from fraudguard.benchmark.contracts import BenchmarkRecord, ExcludedRow, TimeBin


def _identity(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BenchmarkSplitConfig:
    dataset_id: str
    mode: Literal["expanding", "rolling"] = "expanding"
    folds: int = 5
    min_train_bins: int = 2
    validation_bins: int = 1
    gap_bins: int = 0
    holdout_bins: int = 1
    rolling_train_bins: int | None = None
    require_both_classes: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if (self.dataset_id not in {"paysim-v2", "ulb-creditcard-v3", "ibm-aml-hi-small-v8"}
            or self.mode not in {"expanding", "rolling"}
            or min(self.folds, self.min_train_bins, self.validation_bins,
                   self.holdout_bins) < 1 or self.gap_bins < 0 or self.seed < 0):
            raise ValueError("Invalid benchmark split configuration")
        if self.mode == "rolling" and (self.rolling_train_bins is None
                                       or self.rolling_train_bins < self.min_train_bins):
            raise ValueError("Rolling mode needs a sufficient bounded training window")
        if self.mode == "expanding" and self.rolling_train_bins is not None:
            raise ValueError("Expanding mode cannot specify a rolling window")

    @property
    def identity(self) -> str:
        return _identity(asdict(self))


@dataclass(frozen=True)
class BenchmarkFold:
    number: int
    train_rows: tuple[int, ...]
    validation_rows: tuple[int, ...]
    train_last_bin: TimeBin
    validation_first_bin: TimeBin
    validation_last_bin: TimeBin
    gap_bins: tuple[TimeBin, ...]


@dataclass(frozen=True)
class BenchmarkManifest:
    protocol_version: str
    dataset_id: str
    source_file_sha256: str
    config_id: str
    record_fingerprint: str
    ordered_source_rows: tuple[int, ...]
    folds: tuple[BenchmarkFold, ...]
    holdout_rows: tuple[int, ...]
    holdout_first_bin: TimeBin
    holdout_last_bin: TimeBin
    excluded_rows: tuple[ExcludedRow, ...]
    chronology_policy: str = "SOURCE_TIME_BINS_NO_FABRICATED_UTC"


@dataclass(frozen=True)
class VersionedSplitProfile:
    version: str
    config: BenchmarkSplitConfig
    source_window_status: str
    execution_approved: bool


def load_split_profile(path: Path) -> VersionedSplitProfile:
    """Load a versioned candidate policy; no source window is approved in 7B.1."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (set(payload) != {"version", "config", "source_window_status",
                         "execution_approved"}
        or payload["version"] != "1"
        or payload["source_window_status"] != "UNCONFIGURED"
        or payload["execution_approved"] is not False
        or not isinstance(payload["config"], dict)):
        raise ValueError("Unapproved or invalid temporal split profile")
    if set(payload["config"]) != set(BenchmarkSplitConfig.__dataclass_fields__):
        raise ValueError("Incomplete temporal split configuration")
    config = BenchmarkSplitConfig(**payload["config"])
    if config.folds != 5 or not config.require_both_classes:
        raise ValueError("Candidate split must request five supported folds")
    return VersionedSplitProfile("1", config, "UNCONFIGURED", False)


def split_benchmark(records: tuple[BenchmarkRecord, ...],
                    exclusions: tuple[ExcludedRow, ...],
                    config: BenchmarkSplitConfig) -> BenchmarkManifest:
    if not records:
        raise ValueError("No eligible benchmark observations")
    if len({item.identity for item in records}) != len(records):
        raise ValueError("Duplicate source-row identity")
    files = {(item.dataset_id, item.source_file_sha256) for item in records}
    if len(files) != 1 or next(iter(files))[0] != config.dataset_id:
        raise ValueError("Mixed or wrong benchmark dataset")
    source_sha = records[0].source_file_sha256
    if any(item.dataset_id != config.dataset_id or item.source_file_sha256 != source_sha
           for item in exclusions):
        raise ValueError("Exclusion provenance mismatch")
    if len({item.source_row for item in exclusions}) != len(exclusions) or (
        {item.source_row for item in exclusions} & {item.source_row for item in records}
    ):
        raise ValueError("Duplicate or contradictory exclusion")
    ordered = tuple(sorted(records, key=lambda item: (item.time_bin, item.source_row)))
    bins = tuple(sorted({item.time_bin for item in ordered}))
    first_validation = (len(bins) - config.holdout_bins - config.folds
                        * (config.validation_bins + config.gap_bins))
    if first_validation < config.min_train_bins:
        raise ValueError("Requested folds do not fit before frozen holdout")
    holdout_start = len(bins) - config.holdout_bins
    holdout_bins = set(bins[holdout_start:])
    holdout_rows = tuple(item.source_row for item in ordered if item.time_bin in holdout_bins)
    if not holdout_rows:
        raise ValueError("Empty holdout")
    folds = []
    for number in range(config.folds):
        validation_start = first_validation + number * (
            config.validation_bins + config.gap_bins
        ) + config.gap_bins
        validation_end = validation_start + config.validation_bins
        train_end = validation_start - config.gap_bins
        train_start = (0 if config.mode == "expanding" else
                       max(0, train_end - config.rolling_train_bins))
        training_bins = set(bins[train_start:train_end])
        validation_bins = set(bins[validation_start:validation_end])
        train = tuple(item for item in ordered if item.time_bin in training_bins)
        validation = tuple(item for item in ordered if item.time_bin in validation_bins)
        if not train or not validation or max(training_bins) >= min(validation_bins):
            raise ValueError("Empty or nonchronological fold")
        if config.require_both_classes and any(
            {item.label for item in part} != {0, 1} for part in (train, validation)
        ):
            raise ValueError("Requested fold lacks both source classes")
        folds.append(BenchmarkFold(
            number + 1, tuple(item.source_row for item in train),
            tuple(item.source_row for item in validation), bins[train_end - 1],
            bins[validation_start], bins[validation_end - 1],
            bins[train_end:validation_start],
        ))
    if set(holdout_rows) & {row for fold in folds for row in (
        *fold.train_rows, *fold.validation_rows
    )}:
        raise RuntimeError("Holdout contamination")
    fingerprint = _identity(tuple((item.identity, str(item.time_bin), item.label)
                                  for item in ordered))
    return BenchmarkManifest(
        "1", config.dataset_id, source_sha, config.identity, fingerprint,
        tuple(item.source_row for item in ordered), tuple(folds), holdout_rows,
        bins[holdout_start], bins[-1], tuple(sorted(exclusions, key=lambda item: item.source_row)),
    )
