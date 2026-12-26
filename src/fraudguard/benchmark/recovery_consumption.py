"""Persistent, single-use authorization for the six PaySim recovery fits."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from fraudguard.benchmark.recovery_contract import RecoveryExecutionApproval


def _receipt_path(root: Path, approval_sha256: str) -> Path:
    if (len(approval_sha256) != 64
        or any(char not in "0123456789abcdef" for char in approval_sha256)):
        raise ValueError("Invalid recovery approval digest")
    return root / "data/experiments/.execution_authorizations" / (
        f"paysim-recovery-{approval_sha256}.json"
    )


def require_unconsumed(root: Path, approval_sha256: str) -> None:
    """Reject previously started fitting while leaving failed preflights reusable."""
    if _receipt_path(root, approval_sha256).exists():
        raise PermissionError("Recovery approval was already consumed by a fit")


def consume_before_first_fit(root: Path, approval_sha256: str,
                             approval: RecoveryExecutionApproval, *,
                             execution_id: str, output_dir: Path) -> Path:
    """Atomically claim an approval; never remove the receipt after a fit failure."""
    if (not execution_id or len(execution_id) != 32
        or any(char not in "0123456789abcdef" for char in execution_id)
        or approval.checkpoint_manifest_sha256 == ""
        or not approval.remaining_pairs):
        raise ValueError("Invalid recovery consumption identity")
    receipt = _receipt_path(root, approval_sha256)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1",
        "status": "CONSUMED_BEFORE_FIRST_NATIVE_FIT",
        "approval_sha256": approval_sha256,
        "code_revision": approval.code_revision,
        "original_code_revision": approval.original_code_revision,
        "original_run_id": approval.original_run_id,
        "original_execution_id": approval.original_execution_id,
        "original_approval_sha256": approval.original_approval_sha256,
        "checkpoint_manifest_sha256": approval.checkpoint_manifest_sha256,
        "new_execution_id": execution_id,
        "new_output_dir": str(output_dir.resolve()),
        "authorized_new_pairs": [pair.model_dump() for pair in approval.remaining_pairs],
        "consumed_at_utc": datetime.now(UTC).isoformat(),
    }
    try:
        descriptor = os.open(receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise PermissionError(
            "Recovery approval was already consumed by another execution"
        ) from error
    # A partial receipt is intentionally retained and blocks reuse after any
    # write/fsync failure: the fit cannot start without a durable receipt.
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return receipt


def validate_consumption(root: Path, approval_sha256: str,
                         approval: RecoveryExecutionApproval, *,
                         execution_id: str, output_dir: Path) -> Path:
    """Require the durable receipt to still bind this exact recovery run."""
    receipt = _receipt_path(root, approval_sha256)
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PermissionError("Recovery authorization receipt is missing or damaged") from error
    expected = {
        "version": "1",
        "status": "CONSUMED_BEFORE_FIRST_NATIVE_FIT",
        "approval_sha256": approval_sha256,
        "code_revision": approval.code_revision,
        "original_code_revision": approval.original_code_revision,
        "original_run_id": approval.original_run_id,
        "original_execution_id": approval.original_execution_id,
        "original_approval_sha256": approval.original_approval_sha256,
        "checkpoint_manifest_sha256": approval.checkpoint_manifest_sha256,
        "new_execution_id": execution_id,
        "new_output_dir": str(output_dir.resolve()),
        "authorized_new_pairs": [pair.model_dump() for pair in approval.remaining_pairs],
    }
    if (not isinstance(payload, dict)
        or any(payload.get(key) != value for key, value in expected.items())
        or not isinstance(payload.get("consumed_at_utc"), str)):
        raise PermissionError("Recovery authorization receipt identity changed")
    return receipt
