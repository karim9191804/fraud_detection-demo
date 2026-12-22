"""Create disabled Kaggle notebook templates from one shared outline."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "paysim": ("paysim-v2", "Synthetic fraud research"),
    "ulb": ("ulb-creditcard-v3", "Anonymous card fraud research"),
    "ibm_hi_small": ("ibm-aml-hi-small-v8", "Synthetic laundering-pattern research"),
}


def build() -> None:
    target = ROOT / "notebooks"
    target.mkdir(exist_ok=True)
    for name, (dataset_id, title) in DATASETS.items():
        notebook = {
            "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"}},
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [
                    f"# {title}\n", "Increment 7A template only. Dataset training is disabled. "
                    "Pin an approved Git revision and review dataset rights before Increment 7B.\n",
                ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "RUN_TRAINING = False\n",
                     "EXPECTED_REPOSITORY_REVISION = 'SET_APPROVED_INCREMENT_7B_SHA'\n",
                     f"DATASET_ID = '{dataset_id}'\n",
                     "INPUT_PATH = 'SET_APPROVED_KAGGLE_INPUT_PATH'\n",
                     "assert not RUN_TRAINING, 'Increment 7A prohibits dataset training'\n",
                 ]},
                {"cell_type": "markdown", "metadata": {}, "source": [
                    "## Future approved execution sequence\n",
                    "1. Install the separately pinned optional benchmark dependencies. "
                    "Identify the exact repository revision.\n",
                    "2. Load the versioned dataset manifest, confirm license approval, "
                    "hash the input file and stream CSV rows in bounded batches.\n",
                    "3. Use shared `fraudguard.benchmark` adapters and feature registry. "
                    "Freeze chronological folds and an independent holdout.\n",
                    "4. Fit preprocessing and an approved model only on each training fold. "
                    "Report conditional metrics and uncertainty. Keep holdout sealed.\n",
                    "5. Export only metadata and approved artifacts after manifest review. "
                    "Never include credentials or confidential bank data.\n",
                ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "import csv\n",
                     "import subprocess\n",
                     "from pathlib import Path\n",
                     "from fraudguard.benchmark.contracts import HEADERS, iter_adapt_rows\n",
                     "from fraudguard.benchmark.features import build_feature_rows\n",
                     "from fraudguard.benchmark.temporal import (\n",
                     "    BenchmarkSplitConfig, split_benchmark,\n",
                     ")\n",
                     "from fraudguard.benchmark.preprocessing import (\n",
                     "    PreprocessConfig, fit_for_fold,\n",
                     ")\n",
                     "from fraudguard.benchmark.models import ModelConfig, BenchmarkModel\n",
                     "from fraudguard.benchmark.metrics import evaluate_binary\n",
                     "from fraudguard.datasets.manifest import DatasetManifest, sha256_file\n",
                     "# Increment 7B requires owner-approved execution after all gates pass.\n",
                 ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "def verified_source_rows(input_path, manifest_path):\n",
                     "    revision = subprocess.check_output(\n",
                     "        ['git', 'rev-parse', 'HEAD'], text=True\n",
                     "    ).strip()\n",
                     "    if revision != EXPECTED_REPOSITORY_REVISION:\n",
                     "        raise RuntimeError('Repository revision mismatch')\n",
                     "    manifest = DatasetManifest.model_validate_json(\n",
                     "        Path(manifest_path).read_text(encoding='utf-8')\n",
                     "    )\n",
                     "    source = Path(input_path)\n",
                     "    if manifest.dataset_id != DATASET_ID:\n",
                     "        raise RuntimeError('Dataset identity mismatch')\n",
                     "    if manifest.license_review != 'APPROVED':\n",
                     "        raise RuntimeError('Dataset rights or identity unapproved')\n",
                     "    if manifest.file_sha256.get(source.name) != sha256_file(source):\n",
                     "        raise RuntimeError('Dataset byte fingerprint mismatch')\n",
                     "    with source.open(encoding='utf-8-sig', newline='') as stream:\n",
                     "        reader = csv.reader(stream)\n",
                     "        header = tuple(next(reader))\n",
                     "        if header != HEADERS[DATASET_ID]:\n",
                     "            raise RuntimeError('Dataset schema mismatch')\n",
                     "        for item in iter_adapt_rows(\n",
                     "            DATASET_ID, header, (tuple(row) for row in reader),\n",
                     "            manifest.file_sha256[source.name],\n",
                     "        ):\n",
                     "            yield item\n",
                     "# Stream or spool approved partitions to disk in Increment 7B.\n",
                     "# No dataset rows are read or fitted while RUN_TRAINING is False.\n",
                 ]},
            ],
        }
        (target / f"{name}_benchmark.ipynb").write_text(
            json.dumps(notebook, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    build()
