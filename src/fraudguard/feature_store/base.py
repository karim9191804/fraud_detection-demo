"""Point-in-time history interfaces and explicit coverage assertions."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from fraudguard.contracts.transaction import CanonicalTransaction, normalize_utc


@dataclass(frozen=True)
class CoverageInterval:
    """A source assertion that account history is complete on [start, end)."""

    bank_namespace: str
    source_account_token: str
    start: datetime
    end: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", normalize_utc(self.start))
        object.__setattr__(self, "end", normalize_utc(self.end))
        object.__setattr__(self, "known_at", normalize_utc(self.known_at))
        if not self.bank_namespace or not self.source_account_token or not self.start < self.end:
            raise ValueError("Invalid coverage interval")
        if self.known_at < self.end:
            raise ValueError("Coverage cannot be certified before its end")


class HistoricalStore(Protocol):
    def get(self, bank_namespace: str, transaction_id: str) -> CanonicalTransaction | None: ...

    def events_before(
        self, target: CanonicalTransaction, cutoff: datetime, window_start: datetime
    ) -> tuple[CanonicalTransaction, ...]: ...

    def coverage_known_at(
        self, bank_namespace: str, source_account_token: str, cutoff: datetime
    ) -> tuple[CoverageInterval, ...]: ...
