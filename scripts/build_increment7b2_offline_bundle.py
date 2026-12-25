"""Build a local, sparse, immutable Git checkout for private runtime review.

The resulting ZIP is local only. Uploading project code needs separate approval.
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPARSE_PATHS = (
    "/src/fraudguard/",
    "/configs/benchmark/training/ulb_xgboost.v1.json",
    "/configs/benchmark/training/ulb_lightgbm.v1.json",
    "/configs/benchmark/windows/ulb.v1.json",
    "/configs/datasets/manifests/ulb-creditcard-v3.json",
    "/scripts/smoke_increment7b2_native.py",
    "/scripts/smoke_increment7b2_pipeline.py",
    "/notebooks/ulb_benchmark.ipynb",
    "/.gitignore",
    "/pyproject.toml",
    "/requirements-foundation.lock",
    "/requirements-ml-experiment.txt",
)


def _git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(("git", *args), cwd=cwd, text=True).strip()


def build(revision: str, output: Path) -> None:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("An exact lowercase commit SHA is required")
    if _git("rev-parse", "HEAD") != revision or _git("status", "--porcelain"):
        raise RuntimeError("Bundle source must be the exact clean reviewed commit")
    output = output.resolve()
    if not output.is_relative_to(ROOT / "data") or output.exists():
        raise ValueError("Choose a new ignored output under this workspace's data directory")
    checkout = output.with_suffix("")
    source_bare = output.with_name(output.stem + "_source.git")
    if checkout.exists() or source_bare.exists():
        raise FileExistsError("Bundle checkout or local filtered source already exists")
    checkout.parent.mkdir(parents=True, exist_ok=True)
    _git("clone", "--bare", "--depth", "1", "--single-branch",
         "--branch", "feature/v2-kaggle-training-execution",
         ROOT.resolve().as_uri(), str(source_bare))
    _git("config", "uploadpack.allowFilter", "true", cwd=source_bare)
    _git("clone", "--filter=blob:none", "--depth", "1", "--single-branch",
         "--no-checkout", "--branch", "feature/v2-kaggle-training-execution",
         source_bare.as_uri(), str(checkout))
    _git("sparse-checkout", "set", "--no-cone", *SPARSE_PATHS, cwd=checkout)
    _git("checkout", "--detach", revision, cwd=checkout)
    _git("remote", "remove", "origin", cwd=checkout)
    excluded_blob = subprocess.run(
        ("git", "cat-file", "-e", "HEAD:outputs/models/xgboost_aml.json"),
        cwd=checkout, capture_output=True, check=False,
    )
    if excluded_blob.returncode == 0:
        raise RuntimeError("Excluded V1 artifact blob remains in the filtered checkout")
    if _git("rev-parse", "HEAD", cwd=checkout) != revision:
        raise RuntimeError("Detached checkout revision mismatch")
    if _git("status", "--porcelain", cwd=checkout):
        raise RuntimeError("Sparse checkout is not clean")
    files = sorted(path for path in checkout.rglob("*") if path.is_file())
    if any(any(part in {"data", "outputs", "venv", ".venv"}
               for part in path.relative_to(checkout).parts) for path in files):
        raise RuntimeError("Unexpected data, outputs or environment file in bundle")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(checkout).as_posix())
    if zipfile.ZipFile(output).testzip() is not None:
        raise RuntimeError("Bundle ZIP integrity failed")
    print(f"revision={revision} files={len(files)} bytes={output.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    build(arguments.revision, arguments.output)
