"""Diagnostic chronological class support from aggregate, measured time bins.

This is not a bank-grade as-of splitter: labels have no observed availability.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def diagnose(profile: dict) -> dict:
    bins = profile["time_bins"]
    ordered = sorted(bins, key=lambda value: int(value)
                     if profile["dataset_id"] != "ibm-aml-hi-small-v8" else value)
    if len(ordered) < 14:
        return {"dataset_id": profile["dataset_id"], "five_fold_class_support": "UNVERIFIED",
                "reason": "Fewer than 14 measured bins"}
    width = len(ordered) // 7
    first_validation = len(ordered) - 6 * width

    def window(start: int, stop: int) -> dict:
        selected = ordered[start:stop]
        rows = sum(bins[key][0] for key in selected)
        positive = sum(bins[key][1] for key in selected)
        return {"first_bin": selected[0], "last_bin": selected[-1],
                "rows": rows, "positive": positive, "negative": rows - positive}

    folds = []
    for number in range(5):
        validation_start = first_validation + number * width
        folds.append({"number": number + 1,
                      "train": window(0, validation_start),
                      "validation": window(validation_start, validation_start + width)})
    holdout = window(first_validation + 5 * width, len(ordered))
    support = all(item[part]["positive"] > 0 and item[part]["negative"] > 0
                  for item in folds for part in ("train", "validation"))
    support &= holdout["positive"] > 0 and holdout["negative"] > 0
    return {
        "dataset_id": profile["dataset_id"], "source_file_sha256": profile["file_sha256"],
        "bin_count": len(ordered), "policy": "expanding_5_equal_bin_validations_final_bin_holdout",
        "source_order_decreases": profile.get("source_order_decreases", "UNVERIFIED"),
        "input_order_policy": "SORT_MEASURED_TIME_BINS_WITHOUT_MOVING_ROWS_BETWEEN_BINS",
        "folds": folds, "holdout": holdout,
        "five_fold_class_support": "OBSERVED" if support else "NOT_OBSERVED",
        "bank_grade_as_of_eligibility": "UNVERIFIED_NO_LABEL_AVAILABILITY_OR_FEED_COVERAGE",
    }


if __name__ == "__main__":
    source = ROOT / "docs" / "DATASET_PROFILES"
    output = {}
    for path in sorted(source.glob("*.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        output[profile["dataset_id"]] = diagnose(profile)
    target = ROOT / "docs" / "DATASET_TEMPORAL_PROFILE_SUMMARY.json"
    target.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n", encoding="utf-8")
