"""Synthetic-only quality feature-family and native estimator smoke."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.approved_pipeline import _run_fold_feature_family  # noqa: E402
from fraudguard.benchmark.contracts import HEADERS, adapt_row  # noqa: E402
from fraudguard.benchmark.disk_temporal import (  # noqa: E402
    SourceWindowConfig,
    plan_disk_temporal,
)
from fraudguard.benchmark.indexed_store import IndexedFeatureStore  # noqa: E402
from fraudguard.benchmark.paysim_quality import (  # noqa: E402
    EXPERIMENT_ID,
    FAMILIES,
)
from fraudguard.benchmark.pipeline import BoostingRunConfig  # noqa: E402
from fraudguard.benchmark.scalable import ScalableFeatureConfig  # noqa: E402
from fraudguard.datasets.manifest import sha256_file  # noqa: E402

SOURCE_SHA = "b" * 64


def _rows():
    for step in range(1, 10):
        for index in range(40):
            row_number = 2 + (step - 1) * 40 + index
            values = (str(step), "TRANSFER" if index % 2 else "PAYMENT",
                      str(10 + index % 7), f"origin-{index % 7}", "0", "0",
                      f"destination-{index % 9}", "0", "0",
                      str(int(index % 10 == 0)), "0")
            yield adapt_row("paysim-v2", HEADERS["paysim-v2"], values,
                            SOURCE_SHA, row_number)


def main() -> None:
    scratch = ROOT / "data/experiments/paysim_quality_synthetic_smoke"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="quality-", dir=scratch,
                            ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary)
        with IndexedFeatureStore(folder / "features.sqlite3", "paysim-v2",
                                 SOURCE_SHA) as store:
            receipt = store.ingest(
                _rows(), ScalableFeatureConfig(
                    "paysim-v2", SOURCE_SHA, source_is_ordered=True,
                    feature_set_id="paysim-quality-v2",
                ), expected_source_rows=360, temp_directory=folder,
            )
            windows = SourceWindowConfig(
                "paysim-v2", SOURCE_SHA, 360,
                tuple((step, step) for step in range(4, 9)), (9, 9),
            )
            plan = plan_disk_temporal(store, windows)
            if (not receipt.completed or receipt.feature_set_id != "paysim-quality-v2"
                or len(plan.folds) != 5 or not plan.holdout_sealed):
                raise RuntimeError("Synthetic quality temporal contract failed")
            fold = plan.folds[0]
            if fold.fit_support.positive != 8 or fold.fit_support.negative != 72:
                raise RuntimeError("Synthetic fit-only class support changed")
            approval_limits = SimpleNamespace(max_scratch_mb=128, max_rss_mb=1024)
            configs = {
                family: BoostingRunConfig(
                    dataset_id="paysim-v2", model_family=family,
                    max_training_seconds=120, early_stopping_rounds=5,
                    hyperparameters={"n_estimators": 30},
                ) for family in ("xgboost", "lightgbm")
            }
            summary = []
            first_family_result = None
            for feature_family in FAMILIES:
                result = _run_fold_feature_family(
                    store, fold, dataset_id="paysim-v2", receipt=receipt,
                    folder=folder / "fold-1" / feature_family.name,
                    selected_features=feature_family.selected_features,
                    configs=configs, approval=approval_limits,
                    output_dir=folder, python_executable=Path(sys.executable),
                    early_stop_metric="average_precision",
                    holdout_start=plan.holdout_window[0],
                    synthetic_fixture=True,
                )
                for model_family, report in result["models"].items():
                    if (report["class_weight_ratio"] != 9.0
                        or report["outer_predictions"]["rows"] != 40
                        or report["early_stop_metric"] != "average_precision"):
                        raise RuntimeError("Synthetic quality native result mismatch")
                    summary.append({"feature_family": feature_family.name,
                                    "model_family": model_family,
                                    "feature_columns": len(result["feature_names"]),
                                    "best_iteration": report["best_iteration"]})
                if feature_family.name == "transactional":
                    first_family_result = result
            if first_family_result is None:
                raise RuntimeError("Synthetic reuse source missing")
            reused = {}
            for model_family, model_report in first_family_result["models"].items():
                family_path = folder / "fold-1/transactional"
                artifacts = (
                    family_path / "preprocessing.json",
                    family_path / (f"{model_family}.json" if model_family == "xgboost"
                                   else f"{model_family}.txt"),
                    family_path / f"{model_family}-result.json",
                    family_path / f"{model_family}-outer-validation.jsonl",
                )
                reused[f"1:transactional:{model_family}"] = {
                    "report": model_report,
                    "files": {
                        path.relative_to(folder).as_posix(): {
                            "sha256": sha256_file(path), "bytes": path.stat().st_size,
                        } for path in artifacts
                    },
                }
            recovered_root = folder / "recovered"
            recovered_root.mkdir()

            def reject_new_fit() -> None:
                raise RuntimeError("Synthetic recovery attempted an extra fit")

            restored = _run_fold_feature_family(
                store, fold, dataset_id="paysim-v2", receipt=receipt,
                folder=recovered_root / "fold-1/transactional",
                selected_features=FAMILIES[0].selected_features,
                configs=configs, approval=approval_limits,
                output_dir=recovered_root, python_executable=Path(sys.executable),
                early_stop_metric="average_precision",
                holdout_start=plan.holdout_window[0], synthetic_fixture=True,
                before_first_fit=reject_new_fit, feature_family_name="transactional",
                reused_pairs=reused, reused_root=folder,
            )
            if any(report["provenance"] != "RECOVERY_VERIFIED_REUSE"
                   for report in restored["models"].values()):
                raise RuntimeError("Synthetic verified reuse did not preserve both pairs")
            print(json.dumps({"fixture": "SYNTHETIC_ONLY",
                              "experiment_id": EXPERIMENT_ID,
                              "folds_planned": len(plan.folds),
                              "holdout_sealed": plan.holdout_sealed,
                              "reused_verified_pairs_without_new_fit": 2,
                              "fit_class_ratio": 9.0,
                              "results": summary}, sort_keys=True))


if __name__ == "__main__":
    main()
