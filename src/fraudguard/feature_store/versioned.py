"""Reference immutable status history with point-in-time v1 feature-store views."""

import hashlib
import json
from datetime import datetime

from fraudguard.contracts.lifecycle import LifecycleStatus, TransactionObservation
from fraudguard.contracts.transaction import CanonicalTransaction, TransactionStatus, normalize_utc
from fraudguard.contracts.transaction_v2 import BankingPostingV2
from fraudguard.feature_store.base import CoverageInterval
from fraudguard.feature_store.coverage_v2 import CoverageHistoryStore


def _base_record(transaction: CanonicalTransaction | BankingPostingV2) -> dict:
    payload = transaction.model_dump()
    payload.pop("transaction_status", None)
    return payload


class VersionedHistoricalStore:
    """In-memory protocol 2 reference; observation arrival order does not change as-of state."""

    observation_protocol_version = "2"

    @property
    def coverage_history(self) -> CoverageHistoryStore | None:
        return self._coverage_history

    @property
    def coverage_source_feed(self) -> str | None:
        return self._coverage_source_feed

    def __init__(
        self, coverage_history: CoverageHistoryStore | None = None,
        coverage_source_feed: str | None = None,
    ) -> None:
        if (coverage_history is None) != (coverage_source_feed is None):
            raise ValueError("Certified coverage history and source feed must be supplied together")
        self._revisions: dict[tuple[str, str, str], TransactionObservation] = {}
        self._by_transaction: dict[tuple[str, str], list[TransactionObservation]] = {}
        self._coverage: list[CoverageInterval] = []
        self._coverage_history = coverage_history
        self._coverage_source_feed = coverage_source_feed

    def ingest_observation(self, observation: TransactionObservation) -> bool:
        key = observation.scoped_revision_id
        previous = self._revisions.get(key)
        if previous is not None:
            if previous != observation:
                raise ValueError("Conflicting transaction revision")
            return False
        logical = (observation.bank_namespace, observation.transaction_id)
        existing = self._by_transaction.get(logical, ())
        if existing and (
            type(existing[0].transaction) is not type(observation.transaction)
            or _base_record(existing[0].transaction) != _base_record(observation.transaction)
        ):
            raise ValueError("Conflicting logical transaction identity")
        for item in existing:
            if (item.available_at == observation.available_at
                and item.status_observed_at == observation.status_observed_at
                and item.status != observation.status):
                raise ValueError("Ambiguous equal-time status revisions")
        self._revisions[key] = observation
        self._by_transaction.setdefault(logical, []).append(observation)
        return True

    def resolve_as_of(
        self, bank_namespace: str, transaction_id: str, cutoff: datetime
    ) -> TransactionObservation | None:
        when = normalize_utc(cutoff)
        candidates = [
            item for item in self._by_transaction.get((bank_namespace, transaction_id), ())
            if item.available_at <= when
            and (item.status_effective_at is None or item.status_effective_at <= when)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: (
            item.available_at, item.status_observed_at, item.revision_id
        ))

    def get(self, bank_namespace: str, transaction_id: str) -> CanonicalTransaction | None:
        """Status-free v1 base record for the feature-engine target conflict gate."""
        observations = self._by_transaction.get((bank_namespace, transaction_id), ())
        if not observations or not isinstance(observations[0].transaction, CanonicalTransaction):
            return None
        return observations[0].transaction.model_copy(update={"transaction_status": None})

    def events_before(
        self, target: CanonicalTransaction, cutoff: datetime, window_start: datetime
    ) -> tuple[CanonicalTransaction, ...]:
        when = normalize_utc(cutoff)
        start = normalize_utc(window_start)
        results = []
        for (tenant, transaction_id), _ in self._by_transaction.items():
            if tenant != target.bank_namespace or transaction_id == target.transaction_id:
                continue
            observation = self.resolve_as_of(tenant, transaction_id, when)
            if observation is None or not isinstance(observation.transaction, CanonicalTransaction):
                continue
            transaction = observation.transaction
            if (transaction.source_account_token != target.source_account_token
                or not start <= transaction.event_time < target.event_time
                or transaction.effective_available_at > when):
                continue
            status = (
                TransactionStatus(observation.status.value)
                if observation.status in (
                    LifecycleStatus.PENDING, LifecycleStatus.POSTED,
                    LifecycleStatus.REVERSED, LifecycleStatus.UNKNOWN,
                ) else TransactionStatus.UNKNOWN
            )
            results.append(transaction.model_copy(update={"transaction_status": status}))
        return tuple(sorted(results, key=lambda item: (
            item.event_time, item.effective_available_at, item.transaction_id
        )))

    def postings_as_of(
        self, bank_namespace: str, cutoff: datetime
    ) -> tuple[tuple[BankingPostingV2, LifecycleStatus], ...]:
        """Separate v2 view; v1 FeatureSet does not silently consume bidirectional postings."""
        return tuple((item.transaction, item.status)
                     for item in self.posting_observations_as_of(bank_namespace, cutoff))

    def posting_observations_as_of(
        self, bank_namespace: str, cutoff: datetime
    ) -> tuple[TransactionObservation, ...]:
        """Selected v2 observations retain status and availability provenance."""
        when = normalize_utc(cutoff)
        results = []
        for tenant, transaction_id in self._by_transaction:
            if tenant != bank_namespace:
                continue
            observation = self.resolve_as_of(tenant, transaction_id, when)
            if observation is not None and isinstance(observation.transaction, BankingPostingV2):
                results.append(observation)
        return tuple(sorted(results, key=lambda item: (
            item.event_time, item.transaction_id
        )))

    def declare_coverage(self, interval: CoverageInterval) -> None:
        if self._coverage_history is not None:
            raise ValueError("Legacy coverage cannot mix with certified coverage history")
        if interval not in self._coverage:
            self._coverage.append(interval)

    def coverage_known_at(
        self, bank_namespace: str, source_account_token: str, cutoff: datetime
    ) -> tuple[CoverageInterval, ...]:
        when = normalize_utc(cutoff)
        certified = (self._coverage_history.complete_intervals_as_of(
            bank_namespace, source_account_token, self._coverage_source_feed, when
        ) if self._coverage_history is not None else ())
        return tuple(sorted((item for item in (*self._coverage, *certified)
            if item.bank_namespace == bank_namespace
            and item.source_account_token == source_account_token
            and item.known_at <= when), key=lambda item: (
            item.start, item.end, item.known_at
        )))

    @property
    def identity(self) -> str:
        payload = [item.model_dump(mode="json") for _, item in sorted(self._revisions.items())]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
