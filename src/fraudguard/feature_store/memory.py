"""In-memory reference store; no persistence or production durability guarantee."""

from datetime import datetime

from fraudguard.contracts.transaction import CanonicalTransaction
from fraudguard.feature_store.base import CoverageInterval


class MemoryHistoricalStore:
    def __init__(self) -> None:
        self._events: dict[tuple[str, str], CanonicalTransaction] = {}
        self._coverage: list[CoverageInterval] = []

    def ingest(self, transaction: CanonicalTransaction) -> bool:
        """Return False for an identical replay; reject conflicting scoped IDs."""
        key = transaction.scoped_transaction_id
        previous = self._events.get(key)
        if previous is not None:
            if previous != transaction:
                raise ValueError("Conflicting transaction record")
            return False
        self._events[key] = transaction
        return True

    def declare_coverage(self, interval: CoverageInterval) -> None:
        if not any(
            existing.bank_namespace == interval.bank_namespace
            and existing.source_account_token == interval.source_account_token
            and existing.start == interval.start
            and existing.end == interval.end
            and existing.known_at == interval.known_at
            for existing in self._coverage
        ):
            self._coverage.append(interval)

    def get(self, bank_namespace: str, transaction_id: str) -> CanonicalTransaction | None:
        return self._events.get((bank_namespace, transaction_id))

    def events_before(
        self, target: CanonicalTransaction, cutoff: datetime, window_start: datetime
    ) -> tuple[CanonicalTransaction, ...]:
        eligible = (
            event
            for event in self._events.values()
            if event.bank_namespace == target.bank_namespace
            and event.source_account_token == target.source_account_token
            and event.scoped_transaction_id != target.scoped_transaction_id
            and window_start <= event.event_time < target.event_time
            and event.effective_available_at <= cutoff
        )
        return tuple(
            sorted(
                eligible,
                key=lambda event: (
                    event.event_time,
                    event.effective_available_at,
                    event.transaction_id,
                ),
            )
        )

    def coverage_known_at(
        self, bank_namespace: str, source_account_token: str, cutoff: datetime
    ) -> tuple[CoverageInterval, ...]:
        return tuple(
            sorted(
                (
                    item
                    for item in self._coverage
                    if item.bank_namespace == bank_namespace
                    and item.source_account_token == source_account_token
                    and item.known_at <= cutoff
                ),
                key=lambda item: (item.start, item.end, item.known_at),
            )
        )
