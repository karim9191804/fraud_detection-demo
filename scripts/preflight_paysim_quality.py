"""Full-source PaySim quality diagnostics and resource preflight; no fitting."""

import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.approved_pipeline import _source_rows  # noqa: E402
from fraudguard.benchmark.disk_temporal import (  # noqa: E402
    load_candidate_window_profile,
    plan_disk_temporal,
)
from fraudguard.benchmark.execution_runtime import (  # noqa: E402
    WorkerLimits,
    run_bounded_worker,
)
from fraudguard.benchmark.indexed_store import IndexedFeatureStore  # noqa: E402
from fraudguard.benchmark.matrix_store import materialize_partition  # noqa: E402
from fraudguard.benchmark.paysim_quality import (  # noqa: E402
    EXPERIMENT_ID,
    FAMILIES,
)
from fraudguard.benchmark.preprocessing import (  # noqa: E402
    PreprocessConfig,
    fit_for_rows_indexed,
)
from fraudguard.benchmark.scalable import ScalableFeatureConfig  # noqa: E402
from fraudguard.benchmark.windows_power import execution_scoped_awake  # noqa: E402
from fraudguard.datasets.manifest import sha256_file  # noqa: E402

SOURCE_SHA = "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"
SOURCE = ROOT / "data/raw/paysim/PS_20174392719_1491204439457_log.csv"
EXPECTED_ROWS = 6_362_620
MAX_SCRATCH_MB = 16_384
NUMERIC = ("amount", "prior_origin_count", "prior_destination_count",
           "prior_origin_count_24_steps", "prior_destination_count_24_steps",
           "prior_origin_amount_24_steps", "prior_destination_amount_24_steps",
           "prior_pair_count")


class CohortStats:
    """Streaming aggregate-only support, distributions and numeric redundancy."""

    def __init__(self, *, correlation_enabled: bool = False) -> None:
        self.rows = self.positive = 0
        self.zero = Counter()
        self.minimum = {}
        self.maximum = {}
        self.total = Counter()
        self.categories = {name: Counter() for name in (
            "transaction_type", "origin_amount_pattern_24_steps",
            "destination_amount_pattern_24_steps",
        )}
        self.cohorts = {name: [0, 0] for name in (
            "origin_unseen", "destination_unseen", "pair_unseen",
        )}
        self.square = Counter()
        self.cross = Counter()
        self.correlation_enabled = correlation_enabled

    def add(self, item) -> None:
        values = dict(item.values)
        label = item.record.label
        self.rows += 1
        self.positive += label
        for name in NUMERIC:
            value = float(values[name])
            if not math.isfinite(value):
                raise ValueError("Non-finite quality diagnostic")
            self.total[name] += value
            self.square[name] += value * value
            self.minimum[name] = min(value, self.minimum.get(name, value))
            self.maximum[name] = max(value, self.maximum.get(name, value))
            self.zero[name] += value == 0
        for name, frequencies in self.categories.items():
            frequencies[values[name]] += 1
        for name, field in (("origin_unseen", "prior_origin_count"),
                            ("destination_unseen", "prior_destination_count"),
                            ("pair_unseen", "prior_pair_count")):
            if values[field] == 0:
                self.cohorts[name][0] += 1
                self.cohorts[name][1] += label
        if self.correlation_enabled:
            numeric = tuple(float(values[name]) for name in NUMERIC)
            for left in range(len(NUMERIC)):
                for right in range(left + 1, len(NUMERIC)):
                    self.cross[(NUMERIC[left], NUMERIC[right])] += (
                        numeric[left] * numeric[right]
                    )

    def report(self, *, correlation: bool) -> dict:
        if not self.rows:
            return {"rows": 0, "positive": 0}
        numeric = {
            name: {"min": self.minimum[name], "max": self.maximum[name],
                   "mean": self.total[name] / self.rows,
                   "zero_rows": self.zero[name],
                   "zero_rate": self.zero[name] / self.rows,
                   "nonconstant": self.minimum[name] != self.maximum[name]}
            for name in NUMERIC
        }
        result = {"rows": self.rows, "positive": self.positive,
                  "negative": self.rows - self.positive,
                  "numeric": numeric,
                  "categories": {name: dict(values)
                                 for name, values in self.categories.items()},
                  "cohorts": {name: {"rows": counts[0], "positive": counts[1]}
                              for name, counts in self.cohorts.items()}}
        if correlation:
            correlations = {}
            for (left, right), product in self.cross.items():
                n = self.rows
                numerator = n * product - self.total[left] * self.total[right]
                left_var = n * self.square[left] - self.total[left] ** 2
                right_var = n * self.square[right] - self.total[right] ** 2
                denominator = math.sqrt(max(0, left_var) * max(0, right_var))
                correlations[f"{left}|{right}"] = (
                    numerator / denominator if denominator else None
                )
            result["pearson_numeric_diagnostic"] = correlations
        return result


def _baseline_storage_estimate() -> dict:
    run = ROOT / "data/experiments/paysim_recovery_owner_20261226T184028Z_5d2d32f7"
    report = json.loads((run / "research/research-report.json").read_text(
        encoding="utf-8",
    ))
    if report["holdout_evaluated"] is not False or len(report["folds"]) != 5:
        raise ValueError("Immutable baseline report changed")
    prediction_bytes = prediction_rows = 0
    native_seconds = Counter()
    native_fit_count = Counter()
    model_bytes = Counter()
    model_count = Counter()
    for fold in report["folds"]:
        for family, model in fold["models"].items():
            manifest = model["outer_predictions"]
            path = run / "research" / f"fold-{fold['number']}" / manifest["file"]
            if path.stat().st_size <= 0:
                raise ValueError("Baseline prediction export missing")
            prediction_bytes += path.stat().st_size
            prediction_rows += manifest["rows"]
            if "elapsed_seconds" in model["resources"]:
                native_seconds[family] += model["resources"]["elapsed_seconds"]
                native_fit_count[family] += 1
            if "model_bytes" in model:
                model_bytes[family] += model["model_bytes"]
                model_count[family] += 1
    if prediction_rows != 10_433_980:
        raise ValueError("Baseline prediction support changed")
    if (native_fit_count != {"xgboost": 3, "lightgbm": 3}
        or model_count != native_fit_count):
        raise ValueError("Recovery native-duration evidence changed")
    projected_native_seconds = sum(
        native_seconds[family] / native_fit_count[family] * 15
        for family in ("xgboost", "lightgbm")
    )
    return {"baseline_prediction_rows": prediction_rows,
            "baseline_prediction_bytes": prediction_bytes,
            "bytes_per_prediction": prediction_bytes / prediction_rows,
            "quality_expected_prediction_rows": prediction_rows * 3,
            "quality_expected_prediction_bytes": prediction_bytes * 3,
            "observed_recovery_native_seconds": dict(native_seconds),
            "observed_recovery_native_fit_counts": dict(native_fit_count),
            "projected_30_native_seconds_from_6_observed_fits": projected_native_seconds,
            "observed_recovery_model_bytes": dict(model_bytes),
            "projected_30_model_bytes_from_6_observed_fits": sum(
                model_bytes[family] / model_count[family] * 15
                for family in ("xgboost", "lightgbm")
            )}


def _child(output: Path) -> None:
    started = time.monotonic()
    windows = load_candidate_window_profile(
        ROOT / "configs/benchmark/windows/paysim.v1.json",
    )
    if (windows.source_file_sha256 != SOURCE_SHA
        or windows.expected_source_rows != EXPECTED_ROWS
        or sha256_file(SOURCE) != SOURCE_SHA):
        raise ValueError("Verified PaySim full source identity changed")
    storage_estimate = _baseline_storage_estimate()
    validation = {f"fold-{number}": CohortStats()
                  for number in range(1, 6)}
    development = CohortStats(correlation_enabled=True)
    history_peak = 0

    def observe(item) -> None:
        nonlocal history_peak
        step = item.record.time_bin
        if step >= windows.holdout_window[0]:
            return
        development.add(item)
        for index, (first, last) in enumerate(windows.validation_windows, start=1):
            if first <= step <= last:
                validation[f"fold-{index}"].add(item)
                break
        if item.record.source_row % 20_000 == 0:
            for path in output.glob("*/quality-history.sqlite3"):
                history_peak = max(history_peak, path.stat().st_size)

    with IndexedFeatureStore(output / "features.sqlite3", "paysim-v2",
                             SOURCE_SHA) as store:
        receipt = store.ingest(
            _source_rows("paysim-v2", SOURCE, SOURCE_SHA),
            ScalableFeatureConfig("paysim-v2", SOURCE_SHA,
                                  source_is_ordered=True,
                                  feature_set_id="paysim-quality-v2"),
            expected_source_rows=EXPECTED_ROWS, temp_directory=output,
            on_feature=observe,
        )
        ingestion_seconds = time.monotonic() - started
        plan = plan_disk_temporal(store, windows)
        if (not plan.holdout_sealed or len(plan.folds) != 5
            or receipt.accepted_rows != EXPECTED_ROWS
            or receipt.excluded_rows != 0
            or receipt.feature_set_id != "paysim-quality-v2"):
            raise ValueError("Full-source quality preflight contract failed")
        fold = max(plan.folds, key=lambda candidate: candidate.fit_support.total)
        combined = FAMILIES[2]
        preparation_started = time.monotonic()
        fitted = fit_for_rows_indexed(
            store.iter_bucket_rows(*fold.fit_window), store,
            PreprocessConfig(selected_features=combined.selected_features),
            temp_directory=output,
        )
        matrix_dir = output / "largest-combined-matrices"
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
                role=role, output_dir=matrix_dir,
                max_matrix_mb=MAX_SCRATCH_MB,
            )
            if (matrices[role].positive != support.positive
                or matrices[role].negative != support.negative):
                raise ValueError("Prepared matrix class support changed")
        preparation_seconds = time.monotonic() - preparation_started
        summary = {
            "scope": "FULL_SOURCE_QUALITY_PREFLIGHT_NO_FIT_NO_HOLDOUT_SCORING",
            "experiment_id": EXPERIMENT_ID,
            "source_sha256": SOURCE_SHA,
            "source_rows": EXPECTED_ROWS,
            "accepted_rows": receipt.accepted_rows,
            "excluded_rows": receipt.excluded_rows,
            "record_fingerprint": receipt.record_fingerprint,
            "holdout_sealed": plan.holdout_sealed,
            "folds": len(plan.folds),
            "development_diagnostics": development.report(correlation=True),
            "validation_fold_diagnostics": {
                name: stats.report(correlation=False)
                for name, stats in validation.items()
            },
            "feature_store_bytes": (output / "features.sqlite3").stat().st_size,
            "history_state_peak_sampled_bytes": history_peak,
            "largest_fold": fold.number,
            "combined_transformed_columns": len(fitted.feature_names),
            "largest_matrices": {
                role: {"rows": matrix.rows,
                       "x_bytes": matrix.x_path.stat().st_size,
                       "y_bytes": matrix.y_path.stat().st_size,
                       "positive": matrix.positive,
                       "negative": matrix.negative}
                for role, matrix in matrices.items()
            },
            "largest_role_matrix_projection": {
                role: {"fold": candidate.number,
                       "rows": support.total,
                       "x_bytes_at_observed_combined_columns": (
                           128 + support.total * len(fitted.feature_names) * 4),
                       "y_bytes": 128 + support.total,
                       "basis": "Row support from all five folds; column count "
                                "from measured largest-fit preprocessor."}
                for role in ("train", "inner_stop", "outer_validation")
                for candidate, support in [max(
                    ((item, getattr(item, {
                        "train": "fit_support",
                        "inner_stop": "inner_stop_support",
                        "outer_validation": "validation_support",
                    }[role])) for item in plan.folds),
                    key=lambda pair: pair[1].total,
                )]
            },
            "ingestion_seconds": ingestion_seconds,
            "largest_combined_matrix_preparation_seconds": preparation_seconds,
            "prediction_storage_estimate": storage_estimate,
            "estimated_campaign_seconds_at_baseline_native_rate_plus_preparation": (
                ingestion_seconds + preparation_seconds * 15
                + storage_estimate[
                    "projected_30_native_seconds_from_6_observed_fits"]
            ),
            "estimate_caveat": "Native quality-fit durations and repeated fold "
                               "preparation are unmeasured; estimate is planning only.",
            "measured_at_utc": datetime.now(UTC).isoformat(),
        }
        (output / "preflight-result.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    (output / "INCOMPLETE_PREFLIGHT").unlink()


def _parent() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    output = ROOT / "data/experiments" / (
        "paysim_quality_preflight_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "INCOMPLETE_PREFLIGHT").write_text(
        "Quality full-source preflight incomplete; no model fit was authorized.\n",
        encoding="utf-8",
    )
    limits = WorkerLimits(14400, 5120, MAX_SCRATCH_MB, 6144, 1024, 30)
    with execution_scoped_awake():
        measured = run_bounded_worker(
            (sys.executable, str(Path(__file__).resolve()), "--child", str(output)),
            scratch=output, limits=limits, log_path=output / "preflight.log",
            trace_path=output / "resource-trace.jsonl",
            require_process_tree=True,
        )
    summary = json.loads((output / "preflight-result.json").read_text(
        encoding="utf-8",
    ))
    summary.update({"aggregate_peak_rss_bytes": measured.peak_rss_bytes,
                    "peak_scratch_bytes": measured.peak_scratch_bytes,
                    "total_preflight_seconds": measured.elapsed_seconds})
    (output / "resource-result.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "rows": summary["accepted_rows"],
                      "peak_rss_bytes": measured.peak_rss_bytes,
                      "peak_scratch_bytes": measured.peak_scratch_bytes,
                      "elapsed_seconds": measured.elapsed_seconds}, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit("Use --full-source for the explicit no-fit preflight")
    if len(sys.argv) == 2 and sys.argv[1] == "--full-source":
        _parent()
    elif len(sys.argv) == 3 and sys.argv[1] == "--child":
        _child(Path(sys.argv[2]))
    else:
        raise SystemExit("Invalid PaySim quality preflight invocation")
