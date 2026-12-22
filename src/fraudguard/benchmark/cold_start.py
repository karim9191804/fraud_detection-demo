"""Training-visible benchmark novelty, never a claim of bank-wide newness."""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

from fraudguard.benchmark.contracts import BenchmarkRecord, TimeBin


def benchmark_cohorts(target: BenchmarkRecord,
                      training: tuple[BenchmarkRecord, ...]) -> tuple[str, ...]:
    """Small-fixture reference oracle; full folds use ``TrainingHistoryIndex``."""
    if target.dataset_id == "ulb-creditcard-v3":
        return ("ACCOUNT_CUSTOMER_COLD_START_UNSUPPORTED",)
    if any(item.dataset_id != target.dataset_id
           or item.source_file_sha256 != target.source_file_sha256
           or item.time_bin >= target.time_bin for item in training):
        raise ValueError("Cold Start history must be training-visible and strictly earlier")
    accounts = {item.grouping_ids[0] for item in training}
    counterparties = {item.grouping_ids[1] for item in training}
    cohorts = {"BANK_NEWNESS_UNVERIFIED"}
    cohorts.add("ACCOUNT_KNOWN_IN_TRAINING" if target.grouping_ids[0] in accounts
                else "ACCOUNT_UNSEEN_IN_TRAINING")
    cohorts.add("COUNTERPARTY_OBSERVED_IN_TRAINING"
                if target.grouping_ids[1] in counterparties
                else "COUNTERPARTY_UNSEEN_IN_TRAINING")
    visible_bins = {item.time_bin for item in training}
    if not visible_bins:
        cohorts.add("OBSERVABLE_HISTORY_MISSING")
    elif len(visible_bins) < 3:
        cohorts.add("OBSERVABLE_HISTORY_LIMITED")
    return tuple(sorted(cohorts))


@dataclass(frozen=True)
class ColdStartAssessment:
    cohorts: tuple[str, ...]
    history_status: str
    source_history_available: bool
    bank_newness_certified: bool = False


@dataclass(frozen=True)
class TrainingHistoryIndex:
    """Fold-specific first-seen index; queries never scan every training row."""

    dataset_id: str
    source_file_sha256: str
    origin_first: dict[str, TimeBin]
    destination_first: dict[str, TimeBin]
    observed_bins: tuple[TimeBin, ...]

    @classmethod
    def from_training(cls, dataset_id: str, source_file_sha256: str,
                      training: Iterable[BenchmarkRecord]) -> "TrainingHistoryIndex":
        if dataset_id not in {"paysim-v2", "ulb-creditcard-v3", "ibm-aml-hi-small-v8"}:
            raise ValueError("Unsupported benchmark dataset")
        origin: dict[str, TimeBin] = {}
        destination: dict[str, TimeBin] = {}
        bins: set[TimeBin] = set()
        for item in training:
            if item.dataset_id != dataset_id or item.source_file_sha256 != source_file_sha256:
                raise ValueError("Mixed fold training provenance")
            bins.add(item.time_bin)
            if item.grouping_ids:
                first = origin.get(item.grouping_ids[0])
                if first is None or item.time_bin < first:
                    origin[item.grouping_ids[0]] = item.time_bin
                first = destination.get(item.grouping_ids[1])
                if first is None or item.time_bin < first:
                    destination[item.grouping_ids[1]] = item.time_bin
        return cls(dataset_id, source_file_sha256, origin, destination,
                   tuple(sorted(bins)))

    def classify(self, target: BenchmarkRecord) -> ColdStartAssessment:
        if (target.dataset_id != self.dataset_id
            or target.source_file_sha256 != self.source_file_sha256):
            raise ValueError("Cold Start target provenance mismatch")
        return self.classify_identity(target.time_bin, target.grouping_ids)

    @classmethod
    def from_indexed_metadata(cls, dataset_id: str, source_file_sha256: str,
                              training: Iterable[
                                  tuple[int, TimeBin, int, tuple[str, ...]]
                              ]) -> "TrainingHistoryIndex":
        """Build first-seen history from the training partition only."""
        if dataset_id not in {"paysim-v2", "ulb-creditcard-v3", "ibm-aml-hi-small-v8"}:
            raise ValueError("Unsupported benchmark dataset")
        origin: dict[str, TimeBin] = {}
        destination: dict[str, TimeBin] = {}
        bins: set[TimeBin] = set()
        for _, time_bin, _, grouping in training:
            bins.add(time_bin)
            if grouping:
                if grouping[0] not in origin or time_bin < origin[grouping[0]]:
                    origin[grouping[0]] = time_bin
                if grouping[1] not in destination or time_bin < destination[grouping[1]]:
                    destination[grouping[1]] = time_bin
        return cls(dataset_id, source_file_sha256, origin, destination, tuple(sorted(bins)))

    def classify_identity(self, time_bin: TimeBin,
                          grouping_ids: tuple[str, ...]) -> ColdStartAssessment:
        """Classify an indexed row without reconstructing its source predictors."""
        if self.dataset_id == "ulb-creditcard-v3":
            return ColdStartAssessment(("ACCOUNT_CUSTOMER_COLD_START_UNSUPPORTED",),
                                       "UNSUPPORTED", False)
        if len(grouping_ids) != 2:
            raise ValueError("Supported Cold Start identity requires two source IDs")
        prior_bins = bisect_left(self.observed_bins, time_bin)
        status = ("MISSING" if prior_bins == 0 else
                  "LIMITED" if prior_bins < 3 else "OBSERVED")
        cohorts = {"BANK_NEWNESS_UNVERIFIED"}
        origin_time = self.origin_first.get(grouping_ids[0])
        destination_time = self.destination_first.get(grouping_ids[1])
        cohorts.add("ACCOUNT_KNOWN_IN_TRAINING" if origin_time is not None
                    and origin_time < time_bin else "ACCOUNT_UNSEEN_IN_TRAINING")
        cohorts.add("COUNTERPARTY_OBSERVED_IN_TRAINING" if destination_time is not None
                    and destination_time < time_bin
                    else "COUNTERPARTY_UNSEEN_IN_TRAINING")
        if status == "MISSING":
            cohorts.add("OBSERVABLE_HISTORY_MISSING")
        elif status == "LIMITED":
            cohorts.add("OBSERVABLE_HISTORY_LIMITED")
        return ColdStartAssessment(tuple(sorted(cohorts)), status, prior_bins > 0)
