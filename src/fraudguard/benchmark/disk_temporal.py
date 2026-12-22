"""Disk-indexed, coarse source-time windows for restricted retrospective benchmarks."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from fraudguard.benchmark.indexed_store import Bucket, ClassSupport, IndexedFeatureStore


@dataclass(frozen=True)
class SourceWindowConfig:
    dataset_id: str
    source_file_sha256: str
    expected_source_rows: int
    validation_windows: tuple[tuple[Bucket, Bucket], ...]
    holdout_window: tuple[Bucket, Bucket]
    gap_buckets: int = 0
    max_inner_stop_buckets: int = 3
    execution_approved: bool = False

    def __post_init__(self) -> None:
        if (len(self.validation_windows) != 5
            or type(self.expected_source_rows) is not int or self.expected_source_rows < 1
            or type(self.gap_buckets) is not int or self.gap_buckets < 0
            or type(self.max_inner_stop_buckets) is not int
            or not 1 <= self.max_inner_stop_buckets <= 20):
            raise ValueError("Five bounded chronological validation windows required")
        all_windows = (*self.validation_windows, self.holdout_window)
        if any(type(first) is not type(last) or first > last
               for first, last in all_windows):
            raise ValueError("Invalid source-window boundaries")
        if any(current[1] >= following[0]
               for current, following in zip(all_windows, all_windows[1:], strict=False)):
            raise ValueError("Validation windows or holdout overlap")

    @property
    def identity(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()


def load_candidate_window_profile(path: Path) -> SourceWindowConfig:
    """Tracked profiles remain unapproved; a separate external record gates fitting."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (set(payload) != {"version", "status", "config"}
        or payload["version"] != "1"
        or payload["status"] != "CANDIDATE_UNAPPROVED"
        or set(payload["config"]) != set(SourceWindowConfig.__dataclass_fields__)
        or payload["config"]["execution_approved"] is not False):
        raise ValueError("Invalid or unapproved source-window profile")
    data = payload["config"]
    return SourceWindowConfig(**{
        **data,
        "validation_windows": tuple(tuple(window) for window in data["validation_windows"]),
        "holdout_window": tuple(data["holdout_window"]),
    })


@dataclass(frozen=True)
class DiskFold:
    number: int
    fit_window: tuple[Bucket, Bucket]
    inner_stop_window: tuple[Bucket, Bucket]
    validation_window: tuple[Bucket, Bucket]
    gap_window: tuple[Bucket, Bucket] | None
    fit_support: ClassSupport
    inner_stop_support: ClassSupport
    validation_support: ClassSupport


@dataclass(frozen=True)
class DiskTemporalPlan:
    identity: str
    dataset_id: str
    source_file_sha256: str
    record_fingerprint: str
    exclusion_fingerprint: str
    config_id: str
    folds: tuple[DiskFold, ...]
    holdout_window: tuple[Bucket, Bucket]
    holdout_support: ClassSupport
    holdout_sealed: bool = True


def plan_disk_temporal(store: IndexedFeatureStore,
                       config: SourceWindowConfig) -> DiskTemporalPlan:
    """Freeze five folds from verified source buckets without loading row IDs into RAM."""
    receipt = store.receipt
    if (config.dataset_id != receipt.dataset_id
        or config.source_file_sha256 != receipt.source_file_sha256
        or config.expected_source_rows != receipt.expected_source_rows):
        raise ValueError("Temporal windows do not match validated ingestion receipt")
    support = store.bucket_support()
    buckets = tuple(item.bucket for item in support)
    if not buckets or type(buckets[0]) is not type(config.holdout_window[0]):
        raise ValueError("Source buckets do not match declared window type")
    positions = {bucket: index for index, bucket in enumerate(buckets)}
    if len(positions) != len(buckets):
        raise ValueError("Duplicate source bucket")
    positives = [0]
    negatives = [0]
    for item in support:
        positives.append(positives[-1] + item.classes.positive)
        negatives.append(negatives[-1] + item.classes.negative)

    def window_bounds(window: tuple[Bucket, Bucket]) -> tuple[int, int]:
        first, last = window
        if first not in positions or last not in positions:
            raise ValueError("Temporal window boundary absent from source")
        start, end = positions[first], positions[last]
        if start > end:
            raise ValueError("Reversed source window")
        return start, end

    def class_support(start: int, end: int) -> ClassSupport:
        return ClassSupport(positives[end + 1] - positives[start],
                            negatives[end + 1] - negatives[start])

    holdout_start, holdout_end = window_bounds(config.holdout_window)
    if holdout_end != len(buckets) - 1:
        raise ValueError("Final holdout must include the latest observed bucket")
    folds = []
    previous_end = -1
    for number, window in enumerate(config.validation_windows, start=1):
        start, end = window_bounds(window)
        if start <= previous_end or end >= holdout_start:
            raise ValueError("Overlapping validation or holdout source windows")
        train_end = start - config.gap_buckets - 1
        if train_end < 2:
            raise ValueError("Insufficient initial training source buckets")
        chosen = None
        for inner_bins in range(1, config.max_inner_stop_buckets + 1):
            inner_start = train_end - inner_bins + 1
            if inner_start < 2:
                break
            fit_support = class_support(0, inner_start - 1)
            inner_support = class_support(inner_start, train_end)
            if fit_support.has_both_classes and inner_support.has_both_classes:
                chosen = inner_start, fit_support, inner_support
                break
        validation_support = class_support(start, end)
        if chosen is None or not validation_support.has_both_classes:
            raise ValueError("Fit, inner stop or outer validation lacks both source classes")
        inner_start, fit_support, inner_support = chosen
        gap_window = ((buckets[train_end + 1], buckets[start - 1])
                      if config.gap_buckets else None)
        folds.append(DiskFold(number, (buckets[0], buckets[inner_start - 1]),
                              (buckets[inner_start], buckets[train_end]), window, gap_window,
                              fit_support, inner_support, validation_support))
        previous_end = end
    if previous_end + 1 != holdout_start:
        raise ValueError("Final holdout is not independent")
    holdout_support = class_support(holdout_start, holdout_end)
    payload = (config.identity, receipt.record_fingerprint,
               receipt.exclusion_fingerprint, tuple(asdict(fold) for fold in folds))
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    return DiskTemporalPlan(identity, receipt.dataset_id, receipt.source_file_sha256,
                            receipt.record_fingerprint, receipt.exclusion_fingerprint,
                            config.identity, tuple(folds), config.holdout_window,
                            holdout_support)
