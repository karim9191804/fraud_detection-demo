"""Small real-library XGBoost/LightGBM smoke; never reads public datasets."""

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from fraudguard.benchmark.execution_runtime import (  # noqa: E402
    WorkerLimits,
    run_bounded_worker,
)
from fraudguard.benchmark.native_runner import run_native_fit  # noqa: E402
from fraudguard.benchmark.real_estimators import (  # noqa: E402
    NativeFitRequest,
    predict_saved_native,
)
from fraudguard.benchmark.research_supervision import ResearchRunSupervisor  # noqa: E402
from fraudguard.datasets.manifest import sha256_file  # noqa: E402


def _fixture(folder: Path) -> dict[str, Path]:
    rng = np.random.default_rng(1702)
    paths = {}
    for prefix, size in (("train", 100), ("early", 30), ("validation", 30)):
        x = rng.normal(size=(size, 3)).astype("float32")
        y = (x[:, 0] + 0.4 * x[:, 1] > 0).astype("uint8")
        if set(y.tolist()) != {0, 1}:
            raise RuntimeError("Synthetic fixture lost binary class support")
        for suffix, values in (("x", x), ("y", y)):
            path = folder / f"{prefix}_{suffix}.npy"
            np.save(path, values)
            paths[f"{prefix}_{suffix}"] = path
    return paths


def _run(family: str, root: Path, *, early_stop_metric: str = "logloss") -> dict:
    with TemporaryDirectory(prefix=f"{family}-", dir=root,
                            ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        paths = _fixture(folder)
        request = NativeFitRequest(
            family=family, device="cpu", seed=17, workers=2, rounds=40,
            early_stopping_rounds=6, class_weight_ratio=1.0,
            feature_names=("signal", "related", "noise"),
            train_x=paths["train_x"], train_y=paths["train_y"],
            early_x=paths["early_x"], early_y=paths["early_y"],
            validation_x=paths["validation_x"], validation_y=paths["validation_y"],
            model_path=folder / ("candidate.json" if family == "xgboost"
                                       else "candidate.txt"),
            result_path=folder / "result.json",
            hyperparameters={"learning_rate": 0.1},
            early_stop_metric=early_stop_metric,
        )
        try:
            result = run_native_fit(request, scratch=folder,
                                    limits=WorkerLimits(150, 1024, 128),
                                    synthetic_fixture=True)
        except BaseException:
            log = folder / "native-worker.log"
            if log.is_file():
                print(log.read_text(encoding="utf-8", errors="replace")[-2000:],
                      file=sys.stderr)
            raise
        report = result.report
        if (report["class_order"] != [0, 1] or report["device_used"] != "cpu"
            or report["feature_names"] != list(request.feature_names)
            or report["early_stop_metric"] != early_stop_metric
            or report["reload_max_abs_error"] > 1e-8
            or report["validation_metrics"]["observations"] != 30):
            raise RuntimeError("Actual estimator smoke validation failed")
        loaded = predict_saved_native(
            family, request.model_path, np.load(request.validation_x),
            tree_count=report["best_iteration"],
            feature_names=request.feature_names,
            expected_sha256=sha256_file(request.model_path),
        )
        if not np.allclose(loaded, report["validation_probabilities"],
                           atol=1e-8, rtol=0):
            raise RuntimeError("Saved native inference differs from validation")
        return {"family": family, "version": report["library_version"],
                "early_stop_metric": early_stop_metric,
                "best_iteration": report["best_iteration"],
                "average_precision": report["validation_metrics"]["average_precision"],
                "model_bytes": report["model_bytes"],
                "peak_rss_bytes": result.resources.peak_rss_bytes,
                "peak_scratch_bytes": result.resources.peak_scratch_bytes,
                "elapsed_seconds": result.resources.elapsed_seconds,
                "probabilities": report["validation_probabilities"]}


def _early_stopped_xgboost(root: Path) -> None:
    """Prove the saved full booster must be bounded to its validated range."""
    import xgboost as xgb

    with TemporaryDirectory(prefix="xgboost-early-", dir=root) as directory:
        folder = Path(directory)
        paths = _fixture(folder)
        early_labels = np.load(paths["early_y"])
        np.save(paths["early_y"], 1 - early_labels)
        request = NativeFitRequest(
            family="xgboost", device="cpu", seed=17, workers=2, rounds=30,
            early_stopping_rounds=5, class_weight_ratio=1.0,
            feature_names=("signal", "related", "noise"),
            train_x=paths["train_x"], train_y=paths["train_y"],
            early_x=paths["early_x"], early_y=paths["early_y"],
            validation_x=paths["validation_x"], validation_y=paths["validation_y"],
            model_path=folder / "candidate.json", result_path=folder / "result.json",
            hyperparameters={"learning_rate": 0.2},
        )
        report = run_native_fit(
            request, scratch=folder, limits=WorkerLimits(150, 1024, 128),
            synthetic_fixture=True,
        ).report
        model = xgb.Booster(model_file=str(request.model_path))
        if model.num_boosted_rounds() <= report["best_iteration"]:
            raise RuntimeError("Synthetic fixture did not trigger early stopping")
        matrix = np.load(request.validation_x)
        bounded = predict_saved_native(
            "xgboost", request.model_path, matrix,
            tree_count=report["best_iteration"],
            feature_names=request.feature_names,
            expected_sha256=sha256_file(request.model_path),
        )
        default = model.predict(xgb.DMatrix(matrix, feature_names=["f0", "f1", "f2"]))
        if (not np.allclose(bounded, report["validation_probabilities"],
                            atol=1e-8, rtol=0)
            or np.allclose(default, bounded, atol=1e-8, rtol=0)):
            raise RuntimeError("XGBoost best-tree inference contract failed")


def main() -> None:
    scratch = ROOT / "data" / "experiments" / "increment7b2_smoke"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="supervisor-", dir=scratch) as directory:
        folder = Path(directory)
        output = folder / "output"
        supervisor = ResearchRunSupervisor(folder / "locks", output,
                                           "synthetic-only", "f" * 64,
                                           interval_seconds=0.01)
        supervisor.acquire()
        output.mkdir()
        supervisor.start()
        time.sleep(0.05)
        supervisor.finish()
        trace = [json.loads(line) for line in (
            output / "resource-trace.jsonl"
        ).read_text(encoding="utf-8").splitlines()]
        required = {"available_physical_ram_bytes", "parent_rss_bytes",
                    "worker_rss_bytes", "aggregate_rss_bytes", "scratch_bytes"}
        if (not any(item["event"] == "SAMPLE" and required <= item.keys()
                    for item in trace)
            or trace[-1]["event"] != "COMPLETED"
            or supervisor.lock_path.exists()):
            raise RuntimeError("Native research supervision smoke failed")
    with TemporaryDirectory(prefix="limits-", dir=scratch) as directory:
        folder = Path(directory)
        try:
            run_bounded_worker((sys.executable, "-c", "import time; time.sleep(5)"),
                               scratch=folder, limits=WorkerLimits(1, 1024, 128),
                               require_process_tree=True)
        except TimeoutError:
            pass
        else:
            raise RuntimeError("Process-level deadline was not enforced")
        try:
            run_bounded_worker((sys.executable, "-c",
                                "import time; x=bytearray(100_000_000); time.sleep(5)"),
                               scratch=folder, limits=WorkerLimits(10, 32, 128),
                               require_process_tree=True)
        except MemoryError:
            pass
        else:
            raise RuntimeError("Process-tree RSS budget was not enforced")
    summaries = []
    _early_stopped_xgboost(scratch)
    for family in ("xgboost", "lightgbm"):
        first = _run(family, scratch)
        second = _run(family, scratch)
        if any(abs(a - b) > 1e-6 for a, b in zip(
            first["probabilities"], second["probabilities"], strict=True
        )):
            raise RuntimeError(f"{family} synthetic probabilities are not reproducible")
        first.pop("probabilities")
        summaries.append(first)
        precision_selected = _run(family, scratch,
                                  early_stop_metric="average_precision")
        precision_selected.pop("probabilities")
        summaries.append(precision_selected)
    print(json.dumps({"fixture": "SYNTHETIC_ONLY", "results": summaries},
                     sort_keys=True))


if __name__ == "__main__":
    main()
