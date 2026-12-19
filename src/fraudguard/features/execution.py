"""Reference replay and online entry points using the same transformer."""

from collections.abc import Iterable
from datetime import datetime

from fraudguard.contracts.feature import FeatureResult
from fraudguard.contracts.transaction import CanonicalTransaction
from fraudguard.feature_store.base import CoverageInterval
from fraudguard.feature_store.memory import MemoryHistoricalStore
from fraudguard.features.engine import FeatureEngine


def offline_replay(
    target: CanonicalTransaction,
    decision_cutoff: datetime,
    transactions: Iterable[CanonicalTransaction],
    coverage: Iterable[CoverageInterval],
    *,
    timezone_name: str = "UTC",
) -> FeatureResult:
    """Load a replay snapshot; the engine still applies the historical cutoff."""
    store = MemoryHistoricalStore()
    for transaction in transactions:
        store.ingest(transaction)
    for interval in coverage:
        store.declare_coverage(interval)
    return FeatureEngine(store, timezone_name=timezone_name).compute(target, decision_cutoff)


def online_simulation(
    target: CanonicalTransaction,
    decision_cutoff: datetime,
    store: MemoryHistoricalStore,
    *,
    timezone_name: str = "UTC",
) -> FeatureResult:
    """Evaluate a supplied in-memory snapshot; no implicit clock or ingestion."""
    return FeatureEngine(store, timezone_name=timezone_name).compute(target, decision_cutoff)
