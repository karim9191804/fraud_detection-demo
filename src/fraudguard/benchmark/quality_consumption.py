"""Durable, single-use authorization for the 30-fit PaySim quality campaign."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from fraudguard.benchmark.approval import ExecutionApproval
from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID, FAMILIES


def planned_pairs() -> tuple[tuple[int, str, str], ...]:
    return tuple((fold, feature_family.name, model_family)
                 for fold in range(1, 6) for feature_family in FAMILIES
                 for model_family in ("xgboost", "lightgbm"))


def _receipt_path(root: Path, approval_sha256: str) -> Path:
    if (type(approval_sha256) is not str or len(approval_sha256) != 64
        or any(char not in "0123456789abcdef" for char in approval_sha256)):
        raise ValueError("Invalid quality approval digest")
    return (root / "data/experiments/.execution_authorizations" /
            f"paysim-quality-{approval_sha256}.json")


def require_quality_unconsumed(root: Path, approval_sha256: str) -> None:
    """Keep failed preflights reusable; reject prior fit or recovery publication."""
    if _receipt_path(root, approval_sha256).exists():
        raise PermissionError("PaySim quality approval was already consumed")


def _expected(approval_sha256: str, approval: ExecutionApproval, *,
              execution_id: str, output_dir: Path) -> dict:
    if (approval.feature_experiment_id != EXPERIMENT_ID
        or len(execution_id) != 32
        or any(char not in "0123456789abcdef" for char in execution_id)
        or tuple(approval.allowed_models) != ("xgboost", "lightgbm")):
        raise ValueError("Invalid quality authorization consumption identity")
    return {
        "version": "1",
        "status": "CONSUMED_BEFORE_FIT_OR_RECOVERY_PUBLICATION",
        "approval_sha256": approval_sha256,
        "code_revision": approval.code_revision,
        "source_file_sha256": approval.source_file_sha256,
        "feature_experiment_id": EXPERIMENT_ID,
        "execution_id": execution_id,
        "output_dir": str(output_dir.resolve()),
        "authorized_pairs": planned_pairs(),
    }


def consume_quality_authorization(root: Path, approval_sha256: str,
                                  approval: ExecutionApproval, *,
                                  execution_id: str, output_dir: Path) -> Path:
    """Claim before a native fit or a no-fit recovery publication."""
    receipt = _receipt_path(root, approval_sha256)
    payload = {**_expected(approval_sha256, approval,
                           execution_id=execution_id, output_dir=output_dir),
               "consumed_at_utc": datetime.now(UTC).isoformat()}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise PermissionError("Quality approval was consumed by another run") from error
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def validate_quality_consumption(root: Path, approval_sha256: str,
                                 approval: ExecutionApproval, *,
                                 execution_id: str, output_dir: Path) -> Path:
    receipt = _receipt_path(root, approval_sha256)
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PermissionError("Quality approval receipt is missing or damaged") from error
    expected = _expected(approval_sha256, approval, execution_id=execution_id,
                         output_dir=output_dir)
    if (not isinstance(payload, dict)
        or any(payload.get(key) != value for key, value in expected.items()
               if key != "authorized_pairs")
        or payload.get("authorized_pairs") != [list(pair) for pair in planned_pairs()]
        or not isinstance(payload.get("consumed_at_utc"), str)):
        raise PermissionError("Quality approval receipt identity changed")
    return receipt
