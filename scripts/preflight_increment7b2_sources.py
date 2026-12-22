"""Read-only full-file SHA, schema and physical-row preflight; never fits a model."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudguard.benchmark.contracts import HEADERS  # noqa: E402
from fraudguard.datasets.manifest import DatasetManifest, sha256_file  # noqa: E402

SOURCES = {
    "ulb-creditcard-v3": ROOT / "data/raw/ulb/creditcard.csv",
    "paysim-v2": ROOT / "data/raw/paysim/PS_20174392719_1491204439457_log.csv",
    "ibm-aml-hi-small-v8": ROOT / "data/raw/ibm_aml/HI-Small_Trans.csv",
}


def main() -> None:
    result = {"scope": "READ_ONLY_SOURCE_PREFLIGHT_NO_TRAINING", "datasets": {}}
    for dataset, source in SOURCES.items():
        manifest = DatasetManifest.model_validate_json(
            (ROOT / "configs/datasets/manifests" / f"{dataset}.json")
            .read_text(encoding="utf-8"))
        profile = json.loads((ROOT / "docs/DATASET_PROFILES" / f"{dataset}.json")
                             .read_text(encoding="utf-8"))
        if not source.is_file() or source.name != profile["file_name"]:
            raise FileNotFoundError(f"Verified local source unavailable: {dataset}")
        actual_sha = sha256_file(source)
        if (actual_sha != profile["file_sha256"]
            or actual_sha != manifest.file_sha256.get(source.name)
            or source.stat().st_size != profile["file_bytes"]):
            raise ValueError(f"Source fingerprint or byte count changed: {dataset}")
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = tuple(next(reader))
            if header != HEADERS[dataset] or header != tuple(profile["header"]):
                raise ValueError(f"Source schema changed: {dataset}")
            rows = sum(1 for _ in reader)
        if rows != profile["rows"]:
            raise ValueError(f"Physical source row count changed: {dataset}")
        result["datasets"][dataset] = {
            "file_sha256": actual_sha, "file_bytes": source.stat().st_size,
            "physical_rows": rows, "schema_matched": True,
            "kaggle_version": manifest.kaggle_version,
            "license_review": manifest.license_review,
            "acquisition_lineage": ("UNATTESTED" if dataset == "ibm-aml-hi-small-v8"
                                    else "RECORDED_IN_INCREMENT_6"),
        }
    output = ROOT / "docs/INCREMENT7B2_SOURCE_PREFLIGHT.json"
    output.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n")
                       .encode("utf-8"))
    print(output)


if __name__ == "__main__":
    main()
