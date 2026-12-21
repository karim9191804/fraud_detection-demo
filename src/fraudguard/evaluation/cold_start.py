"""Overlapping as-of-cutoff Cold Start cohorts, never bank-newness guesses."""

from collections import Counter
from datetime import datetime
from itertools import combinations
from typing import Literal

from fraudguard.contracts.evaluation import EvaluationSample
from fraudguard.contracts.feature import CoverageStatus, FeatureStatus
from fraudguard.contracts.transaction import normalize_utc
from fraudguard.contracts.transaction_v2 import BankingPostingV2
from fraudguard.evaluation.manifests import FoldManifest

COHORT_NAMES_V1 = (
    "BANK_NEWNESS_UNVERIFIED", "BENEFICIARY_HISTORY_UNKNOWN", "BENEFICIARY_OBSERVED_30D",
    "BENEFICIARY_UNSEEN_30D", "CERTIFIED_EMPTY_HISTORY_30D",
    "KNOWN_ACCOUNT_IN_TRAINING", "KNOWN_CUSTOMER_IN_TRAINING",
    "LIMITED_HISTORICAL_COVERAGE", "MISSING_BENEFICIARY_IDENTIFIER",
    "MISSING_CUSTOMER_IDENTIFIER", "MISSING_HISTORICAL_COVERAGE",
    "UNSEEN_ACCOUNT_IN_TRAINING", "UNSEEN_CUSTOMER_IN_TRAINING",
)
COHORT_NAMES = tuple(sorted((*COHORT_NAMES_V1, "CERTIFIED_COMPLETE_HISTORY_30D",
                             "CONFLICTING_HISTORICAL_COVERAGE",
                             "UNCERTIFIED_HISTORICAL_COVERAGE")))


def assign_cohorts(
    target: EvaluationSample,
    training: tuple[EvaluationSample, ...],
    training_cutoff: datetime,
) -> tuple[str, ...]:
    """Training novelty and historical observation are separate assertions."""
    cutoff = normalize_utc(training_cutoff)
    if cutoff > target.features.decision_cutoff:
        raise ValueError("Training cutoff cannot follow target decision")
    tx = target.transaction
    prior_training = tuple(sample.transaction for sample in training
        if sample.transaction.bank_namespace == tx.bank_namespace
        and sample.transaction.event_time < cutoff
        and sample.transaction.effective_available_at <= cutoff)
    cohorts: set[str] = {"BANK_NEWNESS_UNVERIFIED"}
    if isinstance(tx, BankingPostingV2):
        cohorts.add("MISSING_CUSTOMER_IDENTIFIER")
        if any(isinstance(item, BankingPostingV2)
               and item.impacted_account_token == tx.impacted_account_token
               for item in prior_training):
            cohorts.add("KNOWN_ACCOUNT_IN_TRAINING")
        else:
            cohorts.add("UNSEEN_ACCOUNT_IN_TRAINING")
        if tx.counterparty_account_token is None:
            cohorts.add("MISSING_BENEFICIARY_IDENTIFIER")
        else:
            cohorts.add("BENEFICIARY_HISTORY_UNKNOWN")
        coverage_state = target.features.coverage_state
        if coverage_state == "PARTIAL":
            cohorts.add("LIMITED_HISTORICAL_COVERAGE")
        elif coverage_state == "MISSING":
            cohorts.add("MISSING_HISTORICAL_COVERAGE")
        elif coverage_state == "CONFLICTING":
            cohorts.add("CONFLICTING_HISTORICAL_COVERAGE")
        elif coverage_state == "UNCERTIFIED":
            cohorts.add("UNCERTIFIED_HISTORICAL_COVERAGE")
        elif target.features.history_unavailable_reasons:
            cohorts.add("UNCERTIFIED_HISTORICAL_COVERAGE")
        elif coverage_state == "CERTIFIED_COMPLETE":
            count = target.features.by_id("incoming_posting_count_30d")
            outgoing = target.features.by_id("outgoing_posting_count_30d")
            if (count.status is FeatureStatus.AVAILABLE
                and outgoing.status is FeatureStatus.AVAILABLE):
                cohorts.add("CERTIFIED_COMPLETE_HISTORY_30D")
            else:
                cohorts.add("UNCERTIFIED_HISTORICAL_COVERAGE")
        elif coverage_state == "CERTIFIED_EMPTY":
            count = target.features.by_id("incoming_posting_count_30d")
            outgoing = target.features.by_id("outgoing_posting_count_30d")
            if (count.status is FeatureStatus.AVAILABLE
                and outgoing.status is FeatureStatus.AVAILABLE
                and count.value == outgoing.value == 0):
                cohorts.add("CERTIFIED_EMPTY_HISTORY_30D")
            else:
                cohorts.add("CONFLICTING_HISTORICAL_COVERAGE")
        else:
            cohorts.add("UNCERTIFIED_HISTORICAL_COVERAGE")
        return tuple(sorted(cohorts))
    if tx.customer_token is None:
        cohorts.add("MISSING_CUSTOMER_IDENTIFIER")
    elif any(item.customer_token == tx.customer_token for item in prior_training):
        cohorts.add("KNOWN_CUSTOMER_IN_TRAINING")
    else:
        cohorts.add("UNSEEN_CUSTOMER_IN_TRAINING")
    if any(item.source_account_token == tx.source_account_token for item in prior_training):
        cohorts.add("KNOWN_ACCOUNT_IN_TRAINING")
    else:
        cohorts.add("UNSEEN_ACCOUNT_IN_TRAINING")
    beneficiary = target.features.by_id("beneficiary_observed_30d")
    if tx.beneficiary_token is None:
        cohorts.add("MISSING_BENEFICIARY_IDENTIFIER")
    elif beneficiary.status is FeatureStatus.AVAILABLE:
        cohorts.add("BENEFICIARY_OBSERVED_30D" if beneficiary.value else "BENEFICIARY_UNSEEN_30D")
    else:
        cohorts.add("BENEFICIARY_HISTORY_UNKNOWN")
    count = target.features.by_id("tx_count_30d")
    coverage = count.coverage
    if coverage is None or coverage.status is CoverageStatus.UNKNOWN:
        cohorts.add("MISSING_HISTORICAL_COVERAGE")
    elif coverage.status is CoverageStatus.PARTIAL:
        cohorts.add("LIMITED_HISTORICAL_COVERAGE")
    elif count.status is FeatureStatus.AVAILABLE and count.value == 0:
        cohorts.add("CERTIFIED_EMPTY_HISTORY_30D")
    return tuple(sorted(cohorts))


def summarize_cohorts(
    assignments: tuple[tuple[str, ...], ...],
    names: tuple[str, ...] = COHORT_NAMES,
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, str, int], ...]]:
    counts = Counter({name: 0 for name in names})
    counts.update(cohort for assignment in assignments for cohort in assignment)
    overlaps = Counter(pair for assignment in assignments
        for pair in combinations(sorted(set(assignment)), 2))
    return (
        tuple(sorted(counts.items())),
        tuple((left, right, count) for (left, right), count in sorted(overlaps.items())),
    )


def entity_disjoint_validation_indices(
    fold: FoldManifest,
    ordered_samples: tuple[EvaluationSample, ...],
    entity: Literal["account", "customer"],
) -> tuple[int, ...]:
    """Optional view within a temporal fold; never replaces its chronology."""
    def token(sample: EvaluationSample) -> str | None:
        tx = sample.transaction
        if isinstance(tx, BankingPostingV2):
            return tx.impacted_account_token if entity == "account" else None
        return tx.source_account_token if entity == "account" else tx.customer_token

    trained = {(ordered_samples[index].transaction.bank_namespace, token(ordered_samples[index]))
               for index in fold.train_indices if token(ordered_samples[index]) is not None}
    return tuple(index for index in fold.validation_indices
        if token(ordered_samples[index]) is not None
        and (ordered_samples[index].transaction.bank_namespace,
             token(ordered_samples[index])) not in trained)
