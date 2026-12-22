"""Recompute unapproved window class support from committed aggregate profiles."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.disk_temporal import load_candidate_window_profile  # noqa: E402
from fraudguard.benchmark.indexed_store import ClassSupport  # noqa: E402
from fraudguard.datasets.manifest import DatasetManifest  # noqa: E402


def _support(counts, keys, first, last):
    selected = keys[keys.index(first):keys.index(last) + 1]
    return ClassSupport(sum(counts[key]["eligible_positive"] for key in selected),
                        sum(counts[key]["eligible_negative"] for key in selected))


def main() -> None:
    profiles = {
        "ulb-creditcard-v3": "ulb",
        "paysim-v2": "paysim",
        "ibm-aml-hi-small-v8": "ibm_hi_small",
    }
    result = {"status": "AGGREGATE_PREFLIGHT_ONLY_NOT_EXECUTION_APPROVAL",
              "datasets": {}}
    for dataset, name in profiles.items():
        profile = json.loads((ROOT / "docs/DATASET_PROFILES" / f"{dataset}.json")
                             .read_text(encoding="utf-8"))
        manifest = DatasetManifest.model_validate_json(
            (ROOT / "configs/datasets/manifests" / f"{dataset}.json")
            .read_text(encoding="utf-8"))
        config = load_candidate_window_profile(
            ROOT / "configs/benchmark/windows" / f"{name}.v1.json")
        if (config.dataset_id != dataset or profile["dataset_id"] != dataset
            or config.expected_source_rows != profile["rows"]
            or config.source_file_sha256 != profile["file_sha256"]
            or config.source_file_sha256 not in manifest.file_sha256.values()
            or profile["invalid_label_rows"] or profile["invalid_time_rows"]
            or profile["invalid_amount_rows"]):
            raise ValueError("Aggregate profile does not support candidate windows")
        counts = profile["time_bins"]
        keys = sorted(counts, key=lambda key: int(key) if dataset != "ibm-aml-hi-small-v8"
                      else key)
        windows = []
        for number, (first, last) in enumerate(config.validation_windows, start=1):
            first_key, last_key = str(first), str(last)
            start = keys.index(first_key)
            end = keys.index(last_key)
            train_end = start - config.gap_buckets - 1
            selected = None
            for size in range(1, config.max_inner_stop_buckets + 1):
                inner_start = train_end - size + 1
                if inner_start < 2:
                    break
                fit = _support(counts, keys, keys[0], keys[inner_start - 1])
                inner = _support(counts, keys, keys[inner_start], keys[train_end])
                if fit.has_both_classes and inner.has_both_classes:
                    selected = (inner_start, fit, inner)
                    break
            validation = _support(counts, keys, first_key, last_key)
            if selected is None or not validation.has_both_classes or end >= keys.index(
                str(config.holdout_window[0])
            ):
                raise ValueError(
                    f"{dataset} fold {number} lacks chronological binary support"
                )
            inner_start, fit, inner = selected
            windows.append({"number": number,
                            "fit": {"first": keys[0], "last": keys[inner_start - 1],
                                    "positive": fit.positive, "negative": fit.negative},
                            "inner_stop": {"first": keys[inner_start],
                                           "last": keys[train_end],
                                           "positive": inner.positive,
                                           "negative": inner.negative},
                            "outer_validation": {"first": first_key, "last": last_key,
                                                 "positive": validation.positive,
                                                 "negative": validation.negative}})
        holdout = _support(counts, keys, str(config.holdout_window[0]),
                           str(config.holdout_window[1]))
        result["datasets"][dataset] = {
            "file_sha256": config.source_file_sha256,
            "expected_source_rows": config.expected_source_rows,
            "window_config_id": config.identity,
            "folds": windows,
            "holdout": {"first": str(config.holdout_window[0]),
                        "last": str(config.holdout_window[1]),
                        "positive": holdout.positive,
                        "negative": holdout.negative,
                        "sealed_for_model_selection": True},
            "license_review": manifest.license_review,
        }
    output = ROOT / "docs/INCREMENT7B2_WINDOW_PREFLIGHT.json"
    output.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n")
                       .encode("utf-8"))
    print(output)


if __name__ == "__main__":
    main()
