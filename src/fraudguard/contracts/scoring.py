"""Minimal scoring result interface; no prediction implementation in Increment 1."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

CONTRACT_VERSION = "1"


class ScoringStatus(StrEnum):
    UNAVAILABLE = "SCORING_UNAVAILABLE"
    SCORED = "SCORED"


@dataclass(frozen=True)
class ScoreResult:
    status: ScoringStatus
    model_version: str | None = None
    probability: float | None = None

    def __post_init__(self) -> None:
        if self.status is ScoringStatus.UNAVAILABLE and self.probability is not None:
            raise ValueError("Unavailable scoring must not contain a probability")
        if self.status is ScoringStatus.SCORED:
            if self.model_version is None or self.probability is None:
                raise ValueError("A score requires a model version and probability")
            if not 0 <= self.probability <= 1:
                raise ValueError("Probability must be between zero and one")


class Scorer(Protocol):
    def score(self, transaction: object) -> ScoreResult: ...
