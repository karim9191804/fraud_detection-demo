"""One-partition-at-a-time native matrices from a completed indexed feature store."""

import hashlib
import math
import shutil
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.preprocessing import FittedPreprocessor
from fraudguard.datasets.manifest import sha256_file


@dataclass(frozen=True)
class MatrixManifest:
    role: str
    rows: int
    positive: int
    negative: int
    feature_names: tuple[str, ...]
    feature_set_columns: int
    x_sha256: str
    y_sha256: str
    source_row_sha256: str
    x_path: Path
    y_path: Path


def materialize_partition(store: IndexedFeatureStore,
                          fitted: FittedPreprocessor,
                          source_rows: Iterable[int], *, row_count: int,
                          label_for_row: Callable[[int], int], role: str,
                          output_dir: Path, max_matrix_mb: int,
                          forbidden_rows: set[int] | None = None) -> MatrixManifest:
    """Write float32/uint8 NPY arrays with bounded Python memory and exact row count."""
    import numpy as np

    _ = store.receipt
    names = fitted.feature_names
    if (role not in {"train", "inner_stop", "outer_validation"}
        or type(row_count) is not int or row_count < 1
        or type(max_matrix_mb) is not int or max_matrix_mb < 1
        or not names or not output_dir.is_dir()):
        raise ValueError("Invalid matrix partition request")
    estimated = row_count * (len(names) * 4 + 1)
    if (estimated > max_matrix_mb * 1024 * 1024
        or estimated > shutil.disk_usage(output_dir).free):
        raise RuntimeError("Matrix exceeds approved disk budget")
    x_path = output_dir / f"{role}_x.npy"
    y_path = output_dir / f"{role}_y.npy"
    if x_path.exists() or y_path.exists():
        raise ValueError("Matrix paths must be new")
    identity_path = output_dir / f"{role}_identity.sqlite3"
    if identity_path.exists():
        raise ValueError("Matrix identity index path must be new")
    identity_db = sqlite3.connect(identity_path)
    identity_db.execute("CREATE TABLE seen (source_row INTEGER PRIMARY KEY)")
    forbidden = forbidden_rows or set()
    positive = 0
    count = 0
    row_digest = hashlib.sha256()
    try:
        x = np.lib.format.open_memmap(x_path, mode="w+", dtype="float32",
                                      shape=(row_count, len(names)))
        y = np.lib.format.open_memmap(y_path, mode="w+", dtype="uint8",
                                      shape=(row_count,))
        for row in source_rows:
            if row in forbidden or count >= row_count:
                raise ValueError("Forbidden or excess matrix source row")
            try:
                identity_db.execute("INSERT INTO seen VALUES (?)", (row,))
            except sqlite3.IntegrityError as error:
                raise ValueError("Duplicate matrix source row") from error
            label = label_for_row(row)
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Unconfirmed matrix label")
            values = fitted.transform(store.get(row))
            if len(values) != len(names) or any(not math.isfinite(value) for value in values):
                raise ValueError("Invalid transformed feature vector")
            x[count] = values
            if not np.isfinite(x[count]).all():
                raise ValueError("Float32 model matrix overflow")
            y[count] = label
            row_digest.update(f"{row}\n".encode("ascii"))
            positive += label
            count += 1
        if count != row_count:
            raise ValueError("Incomplete matrix partition")
        x.flush()
        y.flush()
        del x, y
        identity_db.close()
        identity_path.unlink()
        return MatrixManifest(role, count, positive, count - positive, names, len(names),
                              sha256_file(x_path), sha256_file(y_path),
                              row_digest.hexdigest(), x_path, y_path)
    except BaseException:
        identity_db.close()
        identity_path.unlink(missing_ok=True)
        x_path.unlink(missing_ok=True)
        y_path.unlink(missing_ok=True)
        raise
