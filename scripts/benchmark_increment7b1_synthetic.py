"""Measure small synthetic feature workloads only; never touch selected datasets."""

import json
import platform
import sys
import tracemalloc
from decimal import Decimal
from time import perf_counter

from fraudguard.benchmark.contracts import BenchmarkRecord
from fraudguard.benchmark.features import build_feature_rows_reference
from fraudguard.benchmark.scalable import ScalableFeatureConfig, iter_feature_rows

HASH = "a" * 64


def fixture(size: int) -> tuple[BenchmarkRecord, ...]:
    return tuple(BenchmarkRecord(
        "paysim-v2", HASH, row + 2, str(row // 4 + 1), row // 4 + 1, row % 2,
        (("amount", Decimal("10.00")), ("transaction_type", "TRANSFER")),
        (f"A{row % 200}", f"B{row % 160}"),
    ) for row in range(size))


def measure(mode: str, size: int) -> dict:
    records = fixture(size)
    tracemalloc.start()
    start = perf_counter()
    if mode == "reference":
        count = len(build_feature_rows_reference(records))
    elif mode == "stream":
        config = ScalableFeatureConfig("paysim-v2", HASH, sort_chunk_rows=256,
                                       max_open_runs=8)
        count = sum(1 for _ in iter_feature_rows(reversed(records), config))
    else:
        raise ValueError("Unknown synthetic benchmark mode")
    seconds = perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if count != size:
        raise RuntimeError("Synthetic benchmark lost rows")
    return {"mode": mode, "rows": size, "seconds": round(seconds, 6),
            "python_traced_peak_bytes": peak, "python": platform.python_version(),
            "platform": platform.platform(), "dataset": "SYNTHETIC_PAYSIM_SHAPE"}


def main() -> None:
    cases = (("reference", 400), ("reference", 800),
             ("stream", 400), ("stream", 800), ("stream", 4000))
    for mode, size in cases:
        print(json.dumps(measure(mode, size), sort_keys=True), flush=True)


if __name__ == "__main__":
    sys.exit(main())
