"""Synthetic-only PaySim source-to-native baseline with five sealed folds."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.approved_pipeline import (  # noqa: E402
    training_class_weight_ratio,
    write_outer_predictions,
)
from fraudguard.benchmark.cold_start import TrainingHistoryIndex  # noqa: E402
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

DATASET = "paysim-v2"
SOURCE_SHA = "a" * 64


def synthetic_source():
    row_number = 2
    for step in range(1, 10):
        count = 100 if step < 3 else 40 if step == 9 else 35
        positives = 10 if step < 3 else count // 2
        for index in range(count):
            label = int(index < positives)
            origin = "C_NEW" if step == 4 and index == 0 else f"C{index % 20}"
            values = (
                str(step), "TRANSFER" if label else "PAYMENT",
                "1000" if label else "10", origin, "100", "90",
                f"D{index % 15}", "10", "20", str(label), "0",
            )
            yield adapt_row(DATASET, HEADERS[DATASET], values, SOURCE_SHA,
                            row_number)
            row_number += 1


def main() -> None:
    scratch_root = ROOT / "data/experiments/paysim_synthetic_smoke"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="synthetic-", dir=scratch_root) as directory:
        scratch = Path(directory)
        with IndexedFeatureStore(scratch / "features.sqlite3", DATASET,
                                 SOURCE_SHA) as store:
            receipt = store.ingest(
                synthetic_source(),
                ScalableFeatureConfig(DATASET, SOURCE_SHA,
                                      source_is_ordered=True),
                expected_source_rows=450,
            )
            plan = plan_disk_temporal(
                store, SourceWindowConfig(
                    DATASET, SOURCE_SHA, 450,
                    tuple((step, step) for step in range(4, 9)), (9, 9),
                ),
            )
            if (not receipt.completed or len(plan.folds) != 5
                or not plan.holdout_sealed
                or any(not fold.fit_support.has_both_classes
                       or not fold.inner_stop_support.has_both_classes
                       or not fold.validation_support.has_both_classes
                       for fold in plan.folds)):
                raise RuntimeError("Synthetic PaySim temporal support changed")
            fold = plan.folds[0]
            fitted = fit_for_rows_indexed(
                store.iter_bucket_rows(*fold.fit_window), store,
                PreprocessConfig(), temp_directory=scratch,
            )
            if fitted.feature_names != (
                "amount", "transaction_type=PAYMENT",
                "transaction_type=TRANSFER", "prior_origin_count",
                "prior_destination_count",
            ):
                raise RuntimeError("PaySim transformed feature schema changed")
            history = TrainingHistoryIndex.from_indexed_metadata(
                DATASET, SOURCE_SHA,
                store.iter_bucket_metadata(fold.fit_window[0],
                                           fold.inner_stop_window[1]),
            )
            cohorts = history.classify_identity(4, ("C_NEW", "D0")).cohorts
            if ("ACCOUNT_UNSEEN_IN_TRAINING" not in cohorts
                or "COUNTERPARTY_OBSERVED_IN_TRAINING" not in cohorts):
                raise RuntimeError("PaySim Cold Start cohort changed")
            matrix_dir = scratch / "matrices"
            matrix_dir.mkdir()
            matrices = {}
            for role, window, support in (
                ("train", fold.fit_window, fold.fit_support),
                ("inner_stop", fold.inner_stop_window, fold.inner_stop_support),
                ("outer_validation", fold.validation_window,
                 fold.validation_support),
            ):
                matrices[role] = materialize_partition(
                    store, fitted, store.iter_bucket_rows(*window),
                    row_count=support.total, label_for_row=store.label_for_row,
                    role=role, output_dir=matrix_dir, max_matrix_mb=64,
                )
            ratio = training_class_weight_ratio(fold.fit_support,
                                                "training_ratio")
            if ratio != 9.0:
                raise RuntimeError("PaySim fit-only class ratio changed")
            results = []
            for family in ("xgboost", "lightgbm"):
                request = NativeFitRequest(
                    family, "cpu", 17, 2, 30, 5, ratio,
                    fitted.feature_names,
                    matrices["train"].x_path, matrices["train"].y_path,
                    matrices["inner_stop"].x_path,
                    matrices["inner_stop"].y_path,
                    matrices["outer_validation"].x_path,
                    matrices["outer_validation"].y_path,
                    scratch / (f"{family}.json" if family == "xgboost"
                               else f"{family}.txt"),
                    scratch / f"{family}-result.json",
                )
                result = run_native_fit(
                    request, scratch=scratch,
                    limits=WorkerLimits(150, 1024, 128),
                    synthetic_fixture=True,
                )
                if (result.report["class_support"]["train"] !=
                    {"positive": 20, "negative": 180}
                    or result.report["native_parameters"]["scale_pos_weight"]
                    != ratio
                    or result.report["validation_metrics"]["observations"]
                    != 35
                    or result.report["reload_max_abs_error"] > 1e-8):
                    raise RuntimeError("PaySim native baseline parity changed")
                metadata = tuple(store.iter_bucket_metadata(*fold.validation_window))
                row_digest = hashlib.sha256()
                for source_row, _, _, _ in metadata:
                    row_digest.update(f"{source_row}\n".encode("ascii"))
                if (row_digest.hexdigest()
                    != matrices["outer_validation"].source_row_sha256):
                    raise RuntimeError("PaySim matrix/source order mismatch")
                exported = write_outer_predictions(
                    scratch / f"{family}-validation.jsonl", fold_number=fold.number,
                    metadata=metadata,
                    probabilities=tuple(result.report["validation_probabilities"]),
                    expected_source_row_sha256=(
                        matrices["outer_validation"].source_row_sha256),
                )
                if exported["rows"] != fold.validation_support.total:
                    raise RuntimeError("PaySim synthetic export alignment changed")
                results.append({"family": family,
                                "average_precision": result.report[
                                    "validation_metrics"]["average_precision"],
                                "best_iteration": result.report[
                                    "best_iteration"]})
            print(json.dumps({"fixture": "SYNTHETIC_ONLY", "folds": 5,
                              "holdout_sealed": True,
                              "fit_class_weight": ratio,
                              "cold_start_unseen": True,
                              "results": results}, sort_keys=True))


if __name__ == "__main__":
    main()
