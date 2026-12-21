"""Regenerate the dataset-specific, versioned benchmark feature inventory."""

import csv
from dataclasses import asdict
from pathlib import Path

from fraudguard.benchmark.features import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
FIELDS = tuple(asdict(REGISTRY[0]))


def build(path: Path = ROOT / "docs/BENCHMARK_FEATURESET_REGISTRY.csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in REGISTRY)


if __name__ == "__main__":
    build()
