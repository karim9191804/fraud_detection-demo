"""Training-visible benchmark novelty, never a claim of bank-wide newness."""

from fraudguard.benchmark.contracts import BenchmarkRecord


def benchmark_cohorts(target: BenchmarkRecord,
                      training: tuple[BenchmarkRecord, ...]) -> tuple[str, ...]:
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
