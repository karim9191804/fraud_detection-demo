"""Diagnostic chronological class support from aggregate, measured time bins.

This is not a bank-grade as-of splitter: labels have no observed availability.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def diagnose(profile: dict) -> dict:
    bins = profile["time_bins"]
    required = {"rows", "source_positive", "source_negative", "invalid_label",
                "invalid_amount", "eligible_positive", "eligible_negative"}
    for counts in bins.values():
        if (not isinstance(counts, dict) or set(counts) != required
            or any(type(value) is not int or value < 0 for value in counts.values())
            or counts["source_positive"] + counts["source_negative"]
            + counts["invalid_label"] != counts["rows"]
            or counts["eligible_positive"] > counts["source_positive"]
            or counts["eligible_negative"] > counts["source_negative"]
            or counts["rows"] - counts["eligible_positive"]
            - counts["eligible_negative"] < counts["invalid_label"]
            or counts["rows"] - counts["eligible_positive"]
            - counts["eligible_negative"] < counts["invalid_amount"]):
            raise ValueError("Invalid explicit temporal support bin")
    invalid_time = profile["invalid_time_rows"]
    if (type(invalid_time) is not int or invalid_time < 0
        or sum(counts["rows"] for counts in bins.values()) + invalid_time != profile["rows"]):
        raise ValueError("Temporal bins do not reconcile with source rows")
    for field, bin_field in (("invalid_label_rows", "invalid_label"),
                             ("invalid_amount_rows", "invalid_amount")):
        global_count = profile[field]
        binned_count = sum(counts[bin_field] for counts in bins.values())
        if (type(global_count) is not int or global_count < binned_count
            or global_count > binned_count + invalid_time):
            raise ValueError("Temporal exclusion counts do not reconcile")
    labels = profile["label_counts"]
    if (sum(labels.values()) + profile["invalid_label_rows"] != profile["rows"]
        or any(type(value) is not int or value < 0 for value in labels.values())):
        raise ValueError("Source label counts do not reconcile")
    for label, field in (("1", "source_positive"), ("0", "source_negative")):
        binned_count = sum(counts[field] for counts in bins.values())
        if (labels.get(label, 0) < binned_count
            or labels.get(label, 0) > binned_count + invalid_time):
            raise ValueError("Source class counts do not reconcile")
    ordered = sorted(bins, key=lambda value: int(value)
                     if profile["dataset_id"] != "ibm-aml-hi-small-v8" else value)
    exclusions = {
        "invalid_timestamp": invalid_time,
        "invalid_label": profile["invalid_label_rows"],
        "invalid_amount": profile["invalid_amount_rows"],
    }
    if len(ordered) < 14:
        return {"dataset_id": profile["dataset_id"], "five_fold_class_support": "UNVERIFIED",
                "reason": "Fewer than 14 measured bins",
                "excluded_reason_counts": exclusions,
                "eligible_support_policy": "VALID_TIME_LABEL_AND_AMOUNT_ONLY"}
    width = len(ordered) // 7
    first_validation = len(ordered) - 6 * width

    def window(start: int, stop: int) -> dict:
        selected = ordered[start:stop]
        rows = sum(bins[key]["rows"] for key in selected)
        positive = sum(bins[key]["eligible_positive"] for key in selected)
        negative = sum(bins[key]["eligible_negative"] for key in selected)
        return {"first_bin": selected[0], "last_bin": selected[-1],
                "rows": rows, "positive": positive, "negative": negative,
                "eligible_rows": positive + negative,
                "excluded_invalid_observation": rows - positive - negative,
                "invalid_label": sum(bins[key]["invalid_label"] for key in selected),
                "invalid_amount": sum(bins[key]["invalid_amount"] for key in selected)}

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
        "excluded_reason_counts": exclusions,
        "eligible_support_policy": "VALID_TIME_LABEL_AND_AMOUNT_ONLY",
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
