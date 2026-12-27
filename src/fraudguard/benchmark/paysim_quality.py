"""Versioned PaySim research features from strictly earlier simulator steps.

The baseline feature stream checks source identities and chronological order. This
decorator adds bounded-window account activity without holding full history in RAM.
It is synthetic benchmark research, not certified bank account history.
"""

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from fraudguard.benchmark.scalable import FeatureRow

FEATURE_SET_ID = "paysim-quality-v2"
WINDOW_STEPS = 24

TRANSACTIONAL = ("amount", "transaction_type")
BEHAVIORAL = (
    "prior_origin_count", "prior_destination_count",
    "prior_origin_count_24_steps", "prior_destination_count_24_steps",
    "prior_origin_amount_24_steps", "prior_destination_amount_24_steps",
    "prior_pair_count",
)
INTERACTION = ("origin_amount_pattern_24_steps",
               "destination_amount_pattern_24_steps")


@dataclass(frozen=True)
class FeatureFamily:
    name: str
    selected_features: tuple[str, ...]

    def __post_init__(self) -> None:
        if (self.name not in {"transactional", "behavioral", "combined"}
            or self.selected_features != {
                "transactional": TRANSACTIONAL,
                "behavioral": BEHAVIORAL,
                "combined": TRANSACTIONAL + BEHAVIORAL + INTERACTION,
            }[self.name]):
            raise ValueError("Invalid PaySim quality feature family")


FAMILIES = tuple(FeatureFamily(name, selected) for name, selected in (
    ("transactional", TRANSACTIONAL),
    ("behavioral", BEHAVIORAL),
    ("combined", TRANSACTIONAL + BEHAVIORAL + INTERACTION),
))

EXPERIMENT_DESCRIPTOR = {
    "dataset_id": "paysim-v2",
    "feature_set_id": FEATURE_SET_ID,
    "families": {item.name: item.selected_features for item in FAMILIES},
    "models": ("xgboost", "lightgbm"),
    "chronological_folds": 5,
    "early_stop_metric": "average_precision",
    "native_fits": 30,
    "holdout": "SEALED",
}
EXPERIMENT_ID = hashlib.sha256(json.dumps(
    EXPERIMENT_DESCRIPTOR, sort_keys=True, separators=(",", ":"),
).encode("utf-8")).hexdigest()


def _exact_add(left: Decimal, right: Decimal) -> Decimal:
    """Add finite source amounts without the ambient Decimal context."""
    left_tuple, right_tuple = left.as_tuple(), right.as_tuple()
    exponent = min(left_tuple.exponent, right_tuple.exponent)

    def coefficient(value: Decimal) -> int:
        parts = value.as_tuple()
        digits = int("".join(map(str, parts.digits)))
        signed = -digits if parts.sign else digits
        return signed * 10 ** (parts.exponent - exponent)

    total = coefficient(left) + coefficient(right)
    return Decimal((int(total < 0), tuple(int(ch) for ch in str(abs(total))), exponent))


def _amount_pattern(amount: Decimal, count: Decimal, total: Decimal) -> str:
    if count == 0:
        return "NO_OBSERVED_PRIOR"
    parts = amount.as_tuple()
    coefficient = int("".join(map(str, parts.digits))) * int(count)
    scaled = Decimal((parts.sign, tuple(int(ch) for ch in str(coefficient)),
                      parts.exponent))
    return ("ABOVE_PRIOR_MEAN" if scaled > total
            else "AT_OR_BELOW_PRIOR_MEAN")


def _history(db: sqlite3.Connection, role: str, entity: str,
             step: int) -> tuple[Decimal, Decimal]:
    count = 0
    amount = Decimal(0)
    for n, raw in db.execute(
        "SELECT n, amount FROM entity_step WHERE role=? AND entity=? "
        "AND step>=? AND step<?", (role, entity, step - WINDOW_STEPS, step),
    ):
        count += int(n)
        amount = _exact_add(amount, Decimal(raw))
    return Decimal(count), amount


def iter_quality_feature_rows(
    baseline: Iterable[FeatureRow], *, temp_directory: Path | None = None,
) -> Iterator[FeatureRow]:
    """Append PaySim v2 features, committing each step only after it ends."""
    with TemporaryDirectory(dir=temp_directory) as temporary:
        db = sqlite3.connect(Path(temporary) / "quality-history.sqlite3")
        try:
            db.execute("CREATE TABLE entity_step (role TEXT, entity TEXT, step INTEGER, "
                       "n INTEGER, amount TEXT, PRIMARY KEY(role, entity, step))")
            db.execute("CREATE INDEX entity_step_lookup ON "
                       "entity_step(role, entity, step)")
            db.execute("CREATE TABLE pair_count (origin TEXT, destination TEXT, n INTEGER, "
                       "PRIMARY KEY(origin, destination))")
            pending: dict[tuple[str, str], tuple[int, Decimal]] = {}
            pairs: Counter[tuple[str, str]] = Counter()
            current_step: int | None = None
            cache: dict[tuple[str, str], tuple[Decimal, Decimal]] = {}
            pair_cache: dict[tuple[str, str], Decimal] = {}

            def commit_step(step: int) -> None:
                db.executemany(
                    "INSERT INTO entity_step VALUES (?, ?, ?, ?, ?)",
                    ((role, entity, step, n, str(amount))
                     for (role, entity), (n, amount) in pending.items()),
                )
                db.executemany(
                    "INSERT INTO pair_count VALUES (?, ?, ?) ON CONFLICT(origin, "
                    "destination) DO UPDATE SET n=n+excluded.n",
                    ((origin, destination, n)
                     for (origin, destination), n in pairs.items()),
                )
                db.commit()
                pending.clear()
                pairs.clear()
                cache.clear()
                pair_cache.clear()

            for item in baseline:
                record = item.record
                if record.dataset_id != "paysim-v2" or type(record.time_bin) is not int:
                    raise ValueError("PaySim quality features require PaySim steps")
                step = record.time_bin
                if current_step is not None and step != current_step:
                    if step < current_step:
                        raise ValueError("PaySim quality history is not chronological")
                    commit_step(current_step)
                current_step = step
                origin, destination = record.grouping_ids
                origin_key = ("origin", origin)
                destination_key = ("destination", destination)
                pair_key = (origin, destination)
                for key in (origin_key, destination_key):
                    if key not in cache:
                        cache[key] = _history(db, *key, step)
                if pair_key not in pair_cache:
                    found = db.execute(
                        "SELECT n FROM pair_count WHERE origin=? AND destination=?",
                        pair_key,
                    ).fetchone()
                    pair_cache[pair_key] = Decimal(0 if found is None else found[0])
                origin_count, origin_amount = cache[origin_key]
                destination_count, destination_amount = cache[destination_key]
                amount = dict(record.predictors)["amount"]
                if not isinstance(amount, Decimal) or not amount.is_finite():
                    raise ValueError("Invalid PaySim amount")
                values = item.values + (
                    ("prior_origin_count_24_steps", origin_count),
                    ("prior_destination_count_24_steps", destination_count),
                    ("prior_origin_amount_24_steps", origin_amount),
                    ("prior_destination_amount_24_steps", destination_amount),
                    ("prior_pair_count", pair_cache[pair_key]),
                    ("origin_amount_pattern_24_steps",
                     _amount_pattern(amount, origin_count, origin_amount)),
                    ("destination_amount_pattern_24_steps",
                     _amount_pattern(amount, destination_count, destination_amount)),
                )
                if tuple(name for name, _ in values) != (
                    TRANSACTIONAL + BEHAVIORAL + INTERACTION
                ):
                    raise ValueError("PaySim quality feature schema mismatch")
                yield FeatureRow(record, values)
                for key in (origin_key, destination_key):
                    previous_n, previous_amount = pending.get(key, (0, Decimal(0)))
                    pending[key] = (previous_n + 1, _exact_add(previous_amount, amount))
                pairs[pair_key] += 1
            if current_step is not None:
                commit_step(current_step)
        finally:
            db.close()
