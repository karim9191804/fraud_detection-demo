"""Fold-local deterministic preprocessing; validation and holdout are transform-only."""

import hashlib
import itertools
import math
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import median, pstdev
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from fraudguard.benchmark.contracts import Value
from fraudguard.benchmark.temporal import BenchmarkFold

if TYPE_CHECKING:
    from fraudguard.benchmark.indexed_store import IndexedFeatureStore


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
    training = tuple(features_by_row[row] for row in fold.train_rows)
    source_names = tuple(name for name, _ in training[0])
    if (len(source_names) != len(set(source_names))
        or any(tuple(name for name, _ in row) != source_names for row in training)):
        raise ValueError("Inconsistent training feature schema")
    names = config.selected_features or source_names
    positions = {name: position for position, name in enumerate(source_names)}
    if any(name not in positions for name in names):
        raise ValueError("Selected feature missing from training schema")
    columns: list[NumericColumn | CategoricalColumn] = []
    for name in names:
        values = [row[positions[name]][1] for row in training]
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


def fit_for_fold_indexed(fold: BenchmarkFold | None, store: "IndexedFeatureStore",
                         config: PreprocessConfig, *, temp_directory: Path | None = None,
                         source_rows: Iterable[int] | None = None
                         ) -> FittedPreprocessor:
    """Fit exact medians/vocabulary from training rows using disk-spooled values."""
    if (fold is None) == (source_rows is None):
        raise ValueError("Exactly one training row source is required")
    rows = iter(fold.train_rows if fold is not None else source_rows)
    first_row = next(rows, None)
    if first_row is None:
        raise ValueError("Training features unavailable")
    source_names = tuple(name for name, _ in store.get(first_row))
    if len(source_names) != len(set(source_names)):
        raise ValueError("Duplicate training feature names")
    names = config.selected_features or source_names
    positions = {name: index for index, name in enumerate(source_names)}
    if any(name not in positions for name in names):
        raise ValueError("Selected feature missing from training schema")
    with TemporaryDirectory(dir=temp_directory) as temporary:
        db = sqlite3.connect(Path(temporary) / "preprocessing.sqlite3")
        try:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-2048")
            db.execute("CREATE TABLE numeric_value (feature_index INTEGER, value REAL)")
            db.execute("CREATE TABLE category_value (feature_index INTEGER, "
                       "category TEXT, PRIMARY KEY(feature_index, category))")
            kinds: list[str | None] = [None] * len(names)
            counts = [0] * len(names)
            means = [0.0] * len(names)
            m2_values = [0.0] * len(names)
            for source_row in itertools.chain((first_row,), rows):
                values = store.get(source_row)
                if tuple(name for name, _ in values) != source_names:
                    raise ValueError("Inconsistent training feature schema")
                for index, name in enumerate(names):
                    value = values[positions[name]][1]
                    kind = "numeric" if isinstance(value, Decimal) else "categorical"
                    if kinds[index] is not None and kinds[index] != kind:
                        raise ValueError("Mixed training feature types")
                    kinds[index] = kind
                    if kind == "numeric":
                        number = float(value)
                        if not math.isfinite(number):
                            raise ValueError("Non-finite training feature")
                        db.execute("INSERT INTO numeric_value VALUES (?, ?)", (index, number))
                        counts[index] += 1
                        delta = number - means[index]
                        means[index] += delta / counts[index]
                        m2_values[index] += delta * (number - means[index])
                    else:
                        db.execute("INSERT OR IGNORE INTO category_value VALUES (?, ?)",
                                   (index, value))
            db.execute("CREATE INDEX numeric_order ON numeric_value(feature_index, value)")
            columns: list[NumericColumn | CategoricalColumn] = []
            for index, name in enumerate(names):
                if kinds[index] == "numeric":
                    count = counts[index]
                    middle = count // 2
                    upper = db.execute(
                        "SELECT value FROM numeric_value WHERE feature_index=? "
                        "ORDER BY value LIMIT 1 OFFSET ?", (index, middle),
                    ).fetchone()[0]
                    if count % 2:
                        fill = upper
                    else:
                        lower = db.execute(
                            "SELECT value FROM numeric_value WHERE feature_index=? "
                            "ORDER BY value LIMIT 1 OFFSET ?", (index, middle - 1),
                        ).fetchone()[0]
                        fill = (lower + upper) / 2
                    mean = means[index] if config.numeric_scaling == "standard" else 0.0
                    scale = (math.sqrt(m2_values[index] / count)
                             if config.numeric_scaling == "standard" else 1.0)
                    columns.append(NumericColumn(name, fill, mean, scale or 1.0))
                else:
                    categories = tuple(row[0] for row in db.execute(
                        "SELECT category FROM category_value WHERE feature_index=? "
                        "ORDER BY category", (index,),
                    ))
                    columns.append(CategoricalColumn(name, categories))
            return FittedPreprocessor(fold.train_rows if fold is not None else (),
                                      tuple(columns))
        finally:
            db.close()


def fit_for_rows_indexed(source_rows: Iterable[int], store: "IndexedFeatureStore",
                         config: PreprocessConfig, *, temp_directory: Path | None = None
                         ) -> FittedPreprocessor:
    """Fit a one-pass disk-backed partition without materializing source-row IDs."""
    return fit_for_fold_indexed(None, store, config, temp_directory=temp_directory,
                                source_rows=source_rows)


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
