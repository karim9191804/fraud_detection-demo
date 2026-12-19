"""Minimal scoring result interface; no prediction implementation in Increment 1."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from typing import Protocol

CONTRACT_VERSION = "1"


class ScoringStatus(StrEnum):
    UNAVAILABLE = "SCORING_UNAVAILABLE"
    SCORED = "SCORED"


@dataclass(frozen=True)
class ScoreResult:
    status: ScoringStatus
    model_version: str | None = None
    probability: int | float | Decimal | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not ScoringStatus:
            raise TypeError("status must be a ScoringStatus enum value")
        if self.model_version is not None:
            if type(self.model_version) is not str:
                raise TypeError("model_version must be a string")
            if not self.model_version.strip():
                raise ValueError("model_version must be non-empty")
        if self.status is ScoringStatus.UNAVAILABLE:
            if self.probability is not None:
                raise ValueError("Unavailable scoring must not contain a probability")
            return
        if self.status is ScoringStatus.SCORED:
            if self.model_version is None:
                raise ValueError("A score requires a model version")
            if type(self.probability) not in (int, float, Decimal):
                raise TypeError("A score requires a numeric probability")
            if not isfinite(self.probability) or not 0 <= self.probability <= 1:
                raise ValueError("Probability must be finite and between zero and one")


class Scorer(Protocol):
    def score(self, transaction: object) -> ScoreResult: ...
