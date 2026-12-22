"""Fold-local deterministic preprocessing; validation and holdout are transform-only."""

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from statistics import median, pstdev

from fraudguard.benchmark.contracts import Value
from fraudguard.benchmark.temporal import BenchmarkFold


@dataclass(frozen=True)
class PreprocessConfig:
    numeric_imputation: str = "median"
    categorical_encoding: str = "onehot"
    numeric_scaling: str = "none"
    selected_features: tuple[str, ...] = ()
    training_only_resampling: str = "disabled"
    max_negative_to_positive: int = 10

    def __post_init__(self) -> None:
        if (self.numeric_imputation != "median" or self.categorical_encoding != "onehot"
            or self.numeric_scaling not in {"none", "standard"}
            or self.training_only_resampling not in {"disabled", "deterministic_undersample"}
            or not 1 <= self.max_negative_to_positive <= 100
            or len(set(self.selected_features)) != len(self.selected_features)):
            raise ValueError("Unsupported benchmark preprocessing policy")


@dataclass(frozen=True)
class NumericColumn:
    name: str
    fill: float
    mean: float
    scale: float


@dataclass(frozen=True)
class CategoricalColumn:
    name: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class FittedPreprocessor:
    training_rows: tuple[int, ...]
    columns: tuple[NumericColumn | CategoricalColumn, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for column in self.columns
            for name in (
                (column.name,) if isinstance(column, NumericColumn)
                else tuple(f"{column.name}={category}" for category in column.categories)
            )
        )

    @property
    def numeric(self) -> tuple[tuple[str, float, float, float], ...]:
        return tuple((column.name, column.fill, column.mean, column.scale)
                     for column in self.columns if isinstance(column, NumericColumn))

    @property
    def categorical(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return tuple((column.name, column.categories) for column in self.columns
                     if isinstance(column, CategoricalColumn))

    def artifact_metadata(self) -> dict[str, tuple[str, ...] | int]:
        """Bind future model explanations to the exact transformed vector order."""
        names = self.feature_names
        return {"transformed_feature_names": names, "transformed_feature_count": len(names)}

    def transform(self, values: tuple[tuple[str, Value], ...]) -> tuple[float, ...]:
        record = dict(values)
        output: list[float] = []
        for column in self.columns:
            item = record.get(column.name)
            if isinstance(column, NumericColumn):
                number = float(item) if isinstance(item, Decimal) else column.fill
                output.append((number - column.mean) / column.scale)
            else:
                output.extend(float(item == category) for category in column.categories)
        return tuple(output)


def fit_for_fold(fold: BenchmarkFold,
                 features_by_row: dict[int, tuple[tuple[str, Value], ...]],
                 config: PreprocessConfig) -> FittedPreprocessor:
    if not fold.train_rows or any(row not in features_by_row for row in fold.train_rows):
        raise ValueError("Training features unavailable")
    training = tuple(dict(features_by_row[row]) for row in fold.train_rows)
    names = config.selected_features or tuple(training[0])
    if any(name not in training[0] for name in names):
        raise ValueError("Selected feature missing from training schema")
    columns: list[NumericColumn | CategoricalColumn] = []
    for name in names:
        values = [item.get(name) for item in training]
        observed = [float(value) for value in values if isinstance(value, Decimal)]
        if observed:
            fill = float(median(observed))
            complete = [float(value) if isinstance(value, Decimal) else fill
                        for value in values]
            mean = sum(complete) / len(complete) if config.numeric_scaling == "standard" else 0.0
            scale = pstdev(complete) if config.numeric_scaling == "standard" else 1.0
            columns.append(NumericColumn(name, fill, mean, scale or 1.0))
        else:
            categories = tuple(sorted({value for value in values if isinstance(value, str)}))
            columns.append(CategoricalColumn(name, categories))
    return FittedPreprocessor(fold.train_rows, tuple(columns))


def select_training_rows(fold: BenchmarkFold, labels_by_row: dict[int, int],
                         config: PreprocessConfig, *, seed: int) -> tuple[int, ...]:
    """Optional deterministic undersampling uses train rows only, after split freeze."""
    if seed < 0 or any(labels_by_row.get(row) not in (0, 1) for row in fold.train_rows):
        raise ValueError("Invalid training labels or seed")
    if config.training_only_resampling == "disabled":
        return fold.train_rows
    positive = [row for row in fold.train_rows if labels_by_row[row] == 1]
    negative = [row for row in fold.train_rows if labels_by_row[row] == 0]
    if not positive:
        raise ValueError("Cannot undersample without training positives")
    limit = len(positive) * config.max_negative_to_positive
    chosen_negative = set(sorted(negative, key=lambda row: hashlib.sha256(
        f"{seed}:{row}".encode("ascii")
    ).digest())[:limit])
    return tuple(row for row in fold.train_rows
                 if labels_by_row[row] == 1 or row in chosen_negative)
