"""Create disabled, shared-module Kaggle preparation templates."""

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
                    f"# {title}\n", "Increment 7B.1 preparation template. Dataset training "
                    "is disabled until separate Increment 7B.2 approval.\n",
                ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "RUN_TRAINING = False\n",
                     "EXPECTED_REPOSITORY_REVISION = 'SET_APPROVED_INCREMENT_7B2_SHA'\n",
                     f"DATASET_ID = '{dataset_id}'\n",
                     "INPUT_PATH = 'SET_APPROVED_KAGGLE_INPUT_PATH'\n",
                     f"SPLIT_PROFILE_PATH = 'configs/benchmark/splits/{name}.v1.json'\n",
                     f"MODEL_CONFIG_PATH = 'configs/benchmark/training/{name}_xgboost.v1.json'\n",
                     "assert not RUN_TRAINING, 'Increment 7B.1 prohibits dataset training'\n",
                 ]},
                {"cell_type": "markdown", "metadata": {}, "source": [
                    "## Future approved execution sequence\n",
                    "1. Install the separately pinned optional benchmark dependencies. "
                    "Identify the exact repository revision.\n",
                    "2. Load the versioned dataset manifest, confirm license approval, "
                    "hash the input file and stream CSV rows with explicit exclusions.\n",
                    "3. Use shared external ordering and incremental features. "
                    "Verify dataset-specific chronological windows and the sealed holdout.\n",
                    "4. Fit preprocessing and an approved model only on each training fold. "
                    "Report conditional metrics and uncertainty. Keep holdout sealed.\n",
                    "5. Export only metadata and approved artifacts after manifest review. "
                    "Never include credentials or confidential bank data.\n",
                ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "import csv\n",
                     "import importlib.metadata\n",
                     "import json\n",
                     "import platform\n",
                     "import subprocess\n",
                     "from pathlib import Path\n",
                     "from fraudguard.benchmark.contracts import HEADERS, iter_adapt_rows\n",
                     "from fraudguard.benchmark.scalable import (\n",
                     "    ScalableFeatureConfig, iter_feature_rows,\n",
                     ")\n",
                     "from fraudguard.benchmark.temporal import load_split_profile\n",
                     "from fraudguard.benchmark.pipeline import BoostingRunConfig\n",
                     "from fraudguard.datasets.manifest import DatasetManifest, sha256_file\n",
                     "# Increment 7B.2 requires owner-approved execution.\n",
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
                     "# No dataset rows are read or fitted while RUN_TRAINING is False.\n",
                 ]},
                {"cell_type": "code", "metadata": {}, "execution_count": None,
                 "outputs": [], "source": [
                     "def preparation_config():\n",
                     "    split = load_split_profile(Path(SPLIT_PROFILE_PATH))\n",
                     "    model = BoostingRunConfig.model_validate_json(\n",
                     "        Path(MODEL_CONFIG_PATH).read_text(encoding='utf-8')\n",
                     "    )\n",
                     "    if split.config.dataset_id != DATASET_ID:\n",
                     "        raise RuntimeError('Split dataset mismatch')\n",
                     "    if model.dataset_id != DATASET_ID:\n",
                     "        raise RuntimeError('Dataset-specific configuration mismatch')\n",
                     "    if split.execution_approved or model.run_mode != 'DISABLED':\n",
                     "        raise RuntimeError('7B.1 execution gate was altered')\n",
                     "    return split, model\n",
                     "\n",
                     "def runtime_metadata():\n",
                     "    packages = ('scikit-learn', 'xgboost', 'lightgbm')\n",
                     "    versions = {}\n",
                     "    for package in packages:\n",
                     "        try:\n",
                     "            versions[package] = importlib.metadata.version(package)\n",
                     "        except importlib.metadata.PackageNotFoundError:\n",
                     "            versions[package] = 'NOT_INSTALLED'\n",
                     "    return {'python': platform.python_version(), 'packages': versions}\n",
                     "\n",
                     "def prepared_feature_rows(input_path, manifest_path, on_excluded):\n",
                     "    if not RUN_TRAINING:\n",
                     "        raise PermissionError('7B.2 owner approval required')\n",
                     "    manifest = DatasetManifest.model_validate_json(\n",
                     "        Path(manifest_path).read_text(encoding='utf-8')\n",
                     "    )\n",
                     "    source_sha = manifest.file_sha256.get(Path(input_path).name)\n",
                     "    if source_sha is None:\n",
                     "        raise RuntimeError('Source file absent from manifest')\n",
                     "    config = ScalableFeatureConfig(DATASET_ID, source_sha)\n",
                     "    yield from iter_feature_rows(\n",
                     "        verified_source_rows(input_path, manifest_path), config,\n",
                     "        on_excluded=on_excluded,\n",
                     "    )\n",
                     "\n",
                     "def export_review_metadata(path, metadata):\n",
                     "    if not RUN_TRAINING:\n",
                     "        raise PermissionError('Owner approval required for 7B.2 export')\n",
                     "    Path(path).write_text(json.dumps(metadata, sort_keys=True))\n",
                 ]},
            ],
        }
        (target / f"{name}_benchmark.ipynb").write_text(
            json.dumps(notebook, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    build()
