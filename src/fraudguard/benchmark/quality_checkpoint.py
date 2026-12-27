"""Immutable reviewed recovery input and incremental PaySim quality fit journal."""

import json
from pathlib import Path

from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID
from fraudguard.benchmark.quality_consumption import planned_pairs
from fraudguard.datasets.manifest import sha256_file

JOURNAL_NAME = "quality-checkpoint.json"


def _key(pair: tuple[int, str, str]) -> str:
    return f"{pair[0]}:{pair[1]}:{pair[2]}"


def initialize_quality_journal(path: Path, *, code_revision: str,
                               approval_sha256: str, source_sha256: str,
                               record_fingerprint: str,
                               exclusion_fingerprint: str, plan_identity: str,
                               execution_id: str,
                               recovery_checkpoint_sha256: str | None) -> None:
    """Create a new private journal after full source and fold validation."""
    if path.name != JOURNAL_NAME or path.exists():
        raise ValueError("Quality journal requires a new private path")
    payload = {
        "version": "1",
        "status": "INCOMPLETE_CHECKPOINT",
        "feature_experiment_id": EXPERIMENT_ID,
        "code_revision": code_revision,
        "approval_sha256": approval_sha256,
        "source_file_sha256": source_sha256,
        "record_fingerprint": record_fingerprint,
        "exclusion_fingerprint": exclusion_fingerprint,
        "plan_identity": plan_identity,
        "execution_id": execution_id,
        "recovery_checkpoint_sha256": recovery_checkpoint_sha256,
        "completed_order": [],
        "completed": {},
    }
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")


def record_quality_pair(path: Path, *, pair: tuple[int, str, str],
                        report: dict, artifacts: tuple[Path, ...]) -> None:
    """Atomically publish one finished pair after hashing all private files."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    index = len(payload["completed_order"])
    if (payload.get("status") != "INCOMPLETE_CHECKPOINT"
        or index >= len(planned_pairs()) or pair != planned_pairs()[index]
        or _key(pair) in payload["completed"]):
        raise ValueError("Quality checkpoint pair order or state changed")
    files = {}
    for artifact in artifacts:
        resolved = artifact.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(path.parent.resolve()):
            raise ValueError("Quality checkpoint artifact missing or outside run")
        relative = resolved.relative_to(path.parent.resolve()).as_posix()
        files[relative] = {"sha256": sha256_file(resolved),
                           "bytes": resolved.stat().st_size}
    if len(files) != 4:
        raise ValueError("Quality pair requires four verified artifact files")
    payload["completed_order"].append(_key(pair))
    payload["completed"][_key(pair)] = {"report": report, "files": files}
    pending = path.with_name(path.name + ".partial")
    with pending.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, default=str)
        stream.write("\n")
        stream.flush()
    pending.replace(path)


def load_quality_checkpoint(path: Path, *, expected_sha256: str,
                            private_root: Path, source_sha256: str,
                            code_revision: str) -> dict:
    """Reject active, altered, incomplete or externally unrelated recovery inputs."""
    resolved = path.resolve()
    if (resolved.name != JOURNAL_NAME
        or not resolved.is_relative_to(private_root.resolve())
        or len(expected_sha256) != 64
        or sha256_file(resolved) != expected_sha256
        or not (resolved.parent / "INCOMPLETE_RUN").is_file()
        or (resolved.parent / "research-report.json").exists()):
        raise PermissionError("Unverified incomplete quality checkpoint")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    order = payload.get("completed_order")
    completed = payload.get("completed")
    planned = tuple(map(_key, planned_pairs()))
    if (payload.get("version") != "1"
        or payload.get("status") != "INCOMPLETE_CHECKPOINT"
        or payload.get("feature_experiment_id") != EXPERIMENT_ID
        or payload.get("source_file_sha256") != source_sha256
        or payload.get("code_revision") != code_revision
        or not isinstance(order, list) or not order
        or order != list(planned[:len(order)])
        or not isinstance(completed, dict) or set(completed) != set(order)
        or len(order) > len(planned)):
        raise PermissionError("Quality checkpoint scope or pair sequence changed")
    approval_sha = payload.get("approval_sha256")
    if not isinstance(approval_sha, str) or len(approval_sha) != 64:
        raise PermissionError("Quality checkpoint approval identity missing")
    receipt_path = (private_root / ".execution_authorizations" /
                    f"paysim-quality-{approval_sha}.json")
    try:
        consumption = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PermissionError("Original quality approval consumption missing") from error
    if (consumption.get("status") != "CONSUMED_BEFORE_FIT_OR_RECOVERY_PUBLICATION"
        or consumption.get("approval_sha256") != approval_sha
        or consumption.get("feature_experiment_id") != EXPERIMENT_ID
        or consumption.get("code_revision") != code_revision
        or consumption.get("source_file_sha256") != source_sha256
        or consumption.get("execution_id") != payload.get("execution_id")
        or consumption.get("output_dir") != str(resolved.parent)
        or consumption.get("authorized_pairs") != [
            list(pair) for pair in planned_pairs()
        ]):
        raise PermissionError("Original quality authorization receipt changed")
    for key in order:
        entry = completed[key]
        files = entry.get("files")
        if not isinstance(files, dict) or len(files) != 4:
            raise PermissionError("Quality checkpoint artifact set changed")
        fold, family, model = key.split(":")
        directory = f"fold-{fold}/{family}"
        model_suffix = ".json" if model == "xgboost" else ".txt"
        expected_names = {
            f"{directory}/preprocessing.json",
            f"{directory}/{model}{model_suffix}",
            f"{directory}/{model}-result.json",
            f"{directory}/{model}-outer-validation.jsonl",
        }
        if set(files) != expected_names:
            raise PermissionError("Quality checkpoint pair artifacts changed")
        for name, fingerprint in files.items():
            artifact = (resolved.parent / name).resolve()
            if (not artifact.is_relative_to(resolved.parent)
                or not artifact.is_file()
                or artifact.stat().st_size != fingerprint.get("bytes")
                or sha256_file(artifact) != fingerprint.get("sha256")):
                raise PermissionError("Quality checkpoint artifact integrity changed")
        report = entry.get("report", {})
        if (report.get("model_sha256") != files[
            f"{directory}/{model}{model_suffix}"]["sha256"]
            or report.get("native_result_sha256") != files[
                f"{directory}/{model}-result.json"]["sha256"]
            or report.get("preprocessing_sha256") != files[
                f"{directory}/preprocessing.json"]["sha256"]
            or report.get("outer_predictions", {}).get("sha256") != files[
                f"{directory}/{model}-outer-validation.jsonl"]["sha256"]):
            raise PermissionError("Quality checkpoint model report changed")
    return payload
