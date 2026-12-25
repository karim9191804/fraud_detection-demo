"""Rebuild private outer-validation identities from a completed ULB run.

This reads saved predictions and models; it never fits or reads the holdout.
"""

import argparse
import json
import math
import sqlite3
from decimal import Decimal
from pathlib import Path

from fraudguard.benchmark.metrics import evaluate_binary
from fraudguard.benchmark.preprocessing import (
    CategoricalColumn,
    FittedPreprocessor,
    NumericColumn,
)
from fraudguard.benchmark.real_estimators import predict_saved_native
from fraudguard.datasets.manifest import sha256_file

SOURCE_SHA = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
DATASET_ID = "ulb-creditcard-v3"


def align_outer_predictions(rows, xgboost, lightgbm, *, fold: int,
                            holdout_start: int, seen: set[int]):
    """Keep one stable source identity, label and both scores per outer row."""
    if (type(fold) is not int or fold < 1
        or len(rows) != len(xgboost) or len(rows) != len(lightgbm)):
        raise ValueError("Outer prediction count or fold mismatch")
    for (source_row, bucket, label), x_score, l_score in zip(
        rows, xgboost, lightgbm, strict=True
    ):
        if (type(source_row) is not int or source_row < 1 or source_row in seen
            or type(bucket) is not int or bucket >= holdout_start
            or type(label) is not int or label not in (0, 1)
            or not all(math.isfinite(value) and 0 <= value <= 1
                       for value in (x_score, l_score))):
            raise ValueError("Untrusted or holdout outer prediction identity")
        seen.add(source_row)
        yield {"source_row": source_row, "fold": fold, "label": label,
               "xgboost_probability": x_score,
               "lightgbm_probability": l_score}


def _preprocessor(path: Path) -> FittedPreprocessor:
    payload = json.loads(path.read_text(encoding="utf-8"))
    columns = tuple(
        NumericColumn(**column) if "fill" in column
        else CategoricalColumn(column["name"], tuple(column["categories"]))
        for column in payload["columns"]
    )
    fitted = FittedPreprocessor((), columns)
    if list(fitted.feature_names) != payload["schema"]["transformed_feature_names"]:
        raise ValueError("Saved preprocessing schema changed")
    return fitted


def _values(raw: str):
    return tuple((name, Decimal(value) if kind == "d" else value)
                 for name, kind, value in json.loads(raw))


def export_saved_validation(run_dir: Path, output_dir: Path) -> dict:
    """Export linked validation scores only after exact artifact parity checks."""
    import numpy as np

    if output_dir.exists() or (run_dir / "INCOMPLETE_RUN").exists():
        raise ValueError("Export requires a completed run and a fresh private path")
    report_path = run_dir / "research-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    plan = report["temporal_plan"]
    receipt = report["ingestion_receipt"]
    if (report["status"] != "RESEARCH_CANDIDATE_ONLY"
        or report["dataset_id"] != DATASET_ID
        or report["source_file_sha256"] != SOURCE_SHA
        or not receipt["completed"] or receipt["source_file_sha256"] != SOURCE_SHA
        or report["holdout_evaluated"] is not False
        or plan["holdout_sealed"] is not True
        or len(plan["folds"]) != 5 or len(report["folds"]) != 5):
        raise ValueError("Unverified run or opened final holdout")
    holdout_start = plan["holdout_window"][0]
    if any(fold["validation_window"][1] >= holdout_start
           for fold in plan["folds"]):
        raise ValueError("Validation overlaps the sealed holdout")
    database = run_dir / "features.sqlite3"
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    manifest = {"dataset_id": DATASET_ID, "code_revision": report["code_revision"],
                "source_file_sha256": SOURCE_SHA,
                "dataset_manifest_id": report["dataset_manifest_id"],
                "temporal_plan_id": plan["identity"],
                "split_config_id": plan["config_id"],
                "original_report_sha256": sha256_file(report_path),
                "holdout_evaluated": False, "folds": [], "rows": 0}
    output_dir.mkdir(parents=True)
    marker = output_dir / "INCOMPLETE_EXPORT"
    marker.write_text("Export incomplete; do not use for model selection.\n",
                      encoding="utf-8")
    try:
        provenance = connection.execute(
            "SELECT dataset_id, source_sha256 FROM source_provenance"
        ).fetchall()
        if (provenance != [(DATASET_ID, SOURCE_SHA)]
            or connection.execute("SELECT COUNT(*) FROM record_meta").fetchone()[0]
            != receipt["accepted_rows"]):
            raise ValueError("Indexed source provenance differs from completed receipt")
        seen: set[int] = set()
        output = output_dir / "outer-validation.jsonl"
        with output.open("w", encoding="utf-8", newline="\n") as sink:
            for planned, folded in zip(plan["folds"], report["folds"], strict=True):
                number = planned["number"]
                if number != folded["number"]:
                    raise ValueError("Fold/report identity mismatch")
                first, last = planned["validation_window"]
                source = connection.execute(
                    "SELECT m.source_row, m.bucket, m.label, f.values_json "
                    "FROM record_meta m JOIN feature_row f USING(source_row) "
                    "WHERE m.bucket BETWEEN ? AND ? ORDER BY m.ingest_order",
                    (first, last),
                ).fetchall()
                expected = sum(planned["validation_support"].values())
                if len(source) != expected:
                    raise ValueError("Saved validation row support changed")
                folder = run_dir / f"fold-{number}"
                preprocessing = folder / "preprocessing.json"
                if sha256_file(preprocessing) != folded["models"]["xgboost"][
                    "preprocessing_sha256"
                ]:
                    raise ValueError("Saved preprocessing fingerprint changed")
                fitted = _preprocessor(preprocessing)
                if list(fitted.feature_names) != folded["feature_names"]:
                    raise ValueError("Fold feature order changed")
                matrix = np.asarray(
                    [fitted.transform(_values(raw)) for _, _, _, raw in source],
                    dtype="float32",
                )
                if not np.isfinite(matrix).all():
                    raise ValueError("Rebuilt validation matrix is not finite")
                labels = tuple(int(label) for _, _, label, _ in source)
                if (sum(labels) != planned["validation_support"]["positive"]
                    or len(labels) - sum(labels)
                    != planned["validation_support"]["negative"]):
                    raise ValueError("Saved validation label support changed")
                scores = {}
                identities = {}
                for family in ("xgboost", "lightgbm"):
                    item = folded["models"][family]
                    artifact = folder / ("xgboost.json" if family == "xgboost"
                                         else "lightgbm.txt")
                    result_path = folder / f"{family}-result.json"
                    native = json.loads(result_path.read_text(encoding="utf-8"))
                    if (sha256_file(artifact) != item["model_sha256"]
                        or sha256_file(preprocessing) != item["preprocessing_sha256"]
                        or native["best_iteration"] != item["best_iteration"]
                        or native["feature_names"] != folded["feature_names"]):
                        raise ValueError("Saved model or selection metadata changed")
                    original = np.asarray(native["validation_probabilities"],
                                          dtype="float64")
                    reloaded = predict_saved_native(
                        family, artifact, matrix,
                        tree_count=item["best_iteration"],
                        feature_names=tuple(folded["feature_names"]),
                        expected_sha256=item["model_sha256"],
                    )
                    if (original.shape != reloaded.shape
                        or not np.allclose(original, reloaded, atol=1e-8, rtol=0)):
                        raise ValueError("Saved model differs from original validation scores")
                    metrics = evaluate_binary(labels, tuple(float(v) for v in original))
                    if (not math.isclose(metrics["average_precision"],
                                         item["validation_metrics"]["average_precision"],
                                         rel_tol=0, abs_tol=1e-12)
                        or metrics["confusion_matrix"]
                        != item["validation_metrics"]["confusion_matrix"]):
                        raise ValueError("Saved validation metrics differ from predictions")
                    scores[family] = original.tolist()
                    identities[family] = {"model_sha256": item["model_sha256"],
                                          "result_sha256": sha256_file(result_path),
                                          "best_tree_count": item["best_iteration"]}
                rows = tuple((int(row), int(bucket), int(label))
                             for row, bucket, label, _ in source)
                for item in align_outer_predictions(
                    rows, scores["xgboost"], scores["lightgbm"],
                    fold=number, holdout_start=holdout_start, seen=seen,
                ):
                    sink.write(json.dumps(item, sort_keys=True,
                                          separators=(",", ":")) + "\n")
                manifest["folds"].append({"number": number, "rows": len(rows),
                                          "validation_window": [first, last],
                                          "preprocessing_sha256": sha256_file(preprocessing),
                                          "models": identities})
                manifest["rows"] += len(rows)
        manifest["outer_validation_sha256"] = sha256_file(output)
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        marker.unlink()
        return manifest
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    result = export_saved_validation(arguments.run_dir, arguments.output_dir)
    print(json.dumps({"rows": result["rows"], "folds": len(result["folds"]),
                      "holdout_evaluated": result["holdout_evaluated"],
                      "sha256": result["outer_validation_sha256"]}, sort_keys=True))
