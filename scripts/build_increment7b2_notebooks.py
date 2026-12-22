"""Regenerate disabled-by-default dataset-specific Kaggle execution notebooks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "ulb_benchmark.ipynb": ("ULB card fraud", "ulb-creditcard-v3", "creditcard.csv"),
    "paysim_benchmark.ipynb": ("PaySim simulator", "paysim-v2",
                                "PS_20174392719_1491204439457_log.csv"),
    "ibm_hi_small_benchmark.ipynb": ("IBM HI-Small synthetic AML",
                                       "ibm-aml-hi-small-v8", "HI-Small_Trans.csv"),
}


def _cell(kind: str, content: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": content.splitlines(keepends=True)}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def build() -> None:
    for filename, (title, dataset, source_name) in DATASETS.items():
        introduction = (
            f"# {title} — restricted research candidate\n\n"
            "Increment 7B.2 preparation. Public-source fitting remains disabled by default. "
            "An external owner/legal approval record must bind the exact immutable Git commit, "
            "dataset file SHA-256, source row count, split policy, "
            "model configs and resource budgets. "
            "The final holdout stays sealed until Increment 7C.\n"
        )
        preflight = (
            "import importlib.metadata as metadata\n"
            "import json, os, platform, shutil, subprocess, sys\n"
            "from pathlib import Path\n"
            f"DATASET_ID = {dataset!r}\n"
            f"EXPECTED_FILENAME = {source_name!r}\n"
            "REPO_ROOT = Path(os.environ.get('FRAUDGUARD_REPOSITORY', "
            "'/kaggle/working/fraud_detectionV2')).resolve()\n"
            "RUN_MODE = os.environ.get('FRAUDGUARD_RUN_MODE', 'PREFLIGHT_ONLY')\n"
            "runtime = {'python': sys.version, 'platform': platform.platform(), "
            "'cpu_count': os.cpu_count(), "
            "'disk_free_bytes': shutil.disk_usage('/kaggle/working').free}\n"
            "for package in ('numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'psutil'):\n"
            "    try: runtime[package] = metadata.version(package)\n"
            "    except metadata.PackageNotFoundError: runtime[package] = 'UNAVAILABLE'\n"
            "print(json.dumps(runtime, sort_keys=True))\n"
            "print('Public training gate:', RUN_MODE)\n"
        )
        execute = (
            "if RUN_MODE != 'APPROVED_RESEARCH':\n"
            "    print('Training disabled. No public dataset was read or fitted.')\n"
            "else:\n"
            "    approval_path = Path(os.environ['FRAUDGUARD_APPROVAL_RECORD']).resolve()\n"
            "    approval_sha = os.environ['FRAUDGUARD_APPROVAL_SHA256']\n"
            "    source = Path(os.environ['FRAUDGUARD_SOURCE_FILE']).resolve()\n"
            "    output = Path(os.environ['FRAUDGUARD_PRIVATE_OUTPUT']).resolve()\n"
            "    if source.name != EXPECTED_FILENAME or not REPO_ROOT.is_dir():\n"
            "        raise RuntimeError('Dataset file or immutable repository checkout missing')\n"
            "    sys.path.insert(0, str(REPO_ROOT / 'src'))\n"
            "    from fraudguard.benchmark.approved_pipeline import execute_approved_research\n"
            "    result = execute_approved_research(\n"
            "        DATASET_ID, source, approval_path=approval_path,\n"
            "        approval_sha256=approval_sha, output_dir=output,\n"
            "        python_executable=Path(sys.executable))\n"
            "    print(json.dumps({'status': result['status'], 'folds': len(result['folds']),\n"
            "                      'holdout_evaluated': "
            "result['holdout_evaluated']}, sort_keys=True))\n"
        )
        notebook = {"nbformat": 4, "nbformat_minor": 5,
                    "metadata": {"kernelspec": {"display_name": "Python 3",
                                                "language": "python", "name": "python3"}},
                    "cells": [_cell("markdown", introduction),
                              _cell("code", preflight), _cell("code", execute)]}
        path = ROOT / "notebooks" / filename
        path.write_bytes((json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
                         .encode("utf-8"))
        print(path)


if __name__ == "__main__":
    build()
