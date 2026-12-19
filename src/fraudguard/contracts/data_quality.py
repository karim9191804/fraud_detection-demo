"""Safe machine-readable adapter outcomes. Never include raw source values."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fraudguard.contracts.transaction import CanonicalTransaction


@dataclass(frozen=True)
class DataQualityIssue:
    code: str
    field: str | None = None
    severity: str = "ERROR"


@dataclass(frozen=True)
class AdaptationResult:
    transaction: "CanonicalTransaction | None"
    issues: tuple[DataQualityIssue, ...] = ()

    @property
    def valid(self) -> bool:
        return self.transaction is not None and not any(i.severity == "ERROR" for i in self.issues)
