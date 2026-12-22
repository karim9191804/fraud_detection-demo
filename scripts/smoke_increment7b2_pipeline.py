"""Synthetic-only source-to-model smoke with sealed holdout and real estimators."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.approved_pipeline import (  # noqa: E402
    training_class_weight_ratio,
)
from fraudguard.benchmark.contracts import HEADERS, adapt_row  # noqa: E402
from fraudguard.benchmark.disk_temporal import (  # noqa: E402
    SourceWindowConfig,
    plan_disk_temporal,
)
from fraudguard.benchmark.execution_runtime import WorkerLimits  # noqa: E402
from fraudguard.benchmark.indexed_store import IndexedFeatureStore  # noqa: E402
from fraudguard.benchmark.matrix_store import materialize_partition  # noqa: E402
from fraudguard.benchmark.native_runner import run_native_fit  # noqa: E402
from fraudguard.benchmark.preprocessing import (  # noqa: E402
    PreprocessConfig,
    fit_for_rows_indexed,
)
from fraudguard.benchmark.real_estimators import NativeFitRequest  # noqa: E402
from fraudguard.benchmark.scalable import ScalableFeatureConfig  # noqa: E402

DATASET = "ulb-creditcard-v3"
SOURCE_SHA = "a" * 64


def _synthetic_source():
    row = 2
    for hour in range(9):
        count = 100 if hour < 2 else 40 if hour == 8 else 35
        positives = 10 if hour < 2 else count // 2
        for index in range(count):
            label = int(index < positives)
            values = (str(hour * 3600 + index),
                      "2" if label else "-2", *("0.1" for _ in range(27)),
                      "10", str(label))
            yield adapt_row(DATASET, HEADERS[DATASET], values, SOURCE_SHA, row)
            row += 1


def main() -> None:
    root = ROOT / "data" / "experiments" / "increment7b2_pipeline"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="synthetic-", dir=root) as directory:
        scratch = Path(directory)
        with IndexedFeatureStore(scratch / "features.sqlite3", DATASET, SOURCE_SHA) as store:
            receipt = store.ingest(_synthetic_source(),
                                   ScalableFeatureConfig(DATASET, SOURCE_SHA,
                                                         source_is_ordered=True),
                                   expected_source_rows=450)
            config = SourceWindowConfig(DATASET, SOURCE_SHA, 450,
                                        tuple((hour, hour) for hour in range(3, 8)),
                                        (8, 8))
            plan = plan_disk_temporal(store, config)
            if (plan.record_fingerprint != receipt.record_fingerprint
                or len(plan.folds) != 5 or not plan.holdout_sealed):
                raise RuntimeError("Ingestion receipt or holdout isolation mismatch")
            fold = plan.folds[0]
            fitted = fit_for_rows_indexed(store.iter_bucket_rows(*fold.fit_window), store,
                                          PreprocessConfig(), temp_directory=scratch)
            matrix_dir = scratch / "matrices"
            matrix_dir.mkdir()
            matrices = {}
            for role, window, support in (
                ("train", fold.fit_window, fold.fit_support),
                ("inner_stop", fold.inner_stop_window, fold.inner_stop_support),
                ("outer_validation", fold.validation_window, fold.validation_support),
            ):
                matrices[role] = materialize_partition(
                    store, fitted, store.iter_bucket_rows(*window),
                    row_count=support.total, label_for_row=store.label_for_row,
                    role=role, output_dir=matrix_dir, max_matrix_mb=64,
                )
                if (matrices[role].positive != support.positive
                    or matrices[role].negative != support.negative):
                    raise RuntimeError("Matrix class support differs from frozen fold")
            if fold.fit_support.positive != 20 or fold.fit_support.negative != 180:
                raise RuntimeError("Synthetic imbalanced fit support changed")
            ratio = training_class_weight_ratio(fold.fit_support, "training_ratio")
            if ratio != 9.0:
                raise RuntimeError("Imbalanced fit weight changed")
            reports = []
            for family in ("xgboost", "lightgbm"):
                request = NativeFitRequest(
                    family, "cpu", 17, 2, 30, 5,
                    ratio, fitted.feature_names,
                    matrices["train"].x_path, matrices["train"].y_path,
                    matrices["inner_stop"].x_path, matrices["inner_stop"].y_path,
                    matrices["outer_validation"].x_path,
                    matrices["outer_validation"].y_path,
                    scratch / (f"{family}.json" if family == "xgboost" else
                               f"{family}.txt"), scratch / f"{family}-report.json",
                )
                result = run_native_fit(request, scratch=scratch,
                                        limits=WorkerLimits(150, 1024, 128),
                                        synthetic_fixture=True)
                for role, matrix in matrices.items():
                    if result.report["class_support"][role] != {
                        "positive": matrix.positive, "negative": matrix.negative,
                    }:
                        raise RuntimeError("Native model labels differ from matrix labels")
                if (result.report["validation_metrics"]["observations"] != 35
                    or result.report["class_weight_ratio"] != 9.0
                    or result.report["native_parameters"]["scale_pos_weight"] != 9.0):
                    raise RuntimeError("Native class weight or validation labels changed")
                reports.append({"family": family,
                                "scale_pos_weight": result.report["native_parameters"]
                                ["scale_pos_weight"],
                                "average_precision": result.report["validation_metrics"]
                                ["average_precision"],
                                "peak_rss_bytes": result.resources.peak_rss_bytes,
                                "elapsed_seconds": result.resources.elapsed_seconds})
            print(json.dumps({"fixture": "SYNTHETIC_ONLY", "receipt_completed": True,
                              "folds": len(plan.folds), "holdout_sealed": True,
                              "fit_support": {"positive": fold.fit_support.positive,
                                              "negative": fold.fit_support.negative},
                              "feature_columns": len(fitted.feature_names),
                              "reports": reports}, sort_keys=True))


if __name__ == "__main__":
    main()
