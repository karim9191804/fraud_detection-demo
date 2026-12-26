"""Fail-closed authorization and immutable checkpoint binding for PaySim recovery."""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraudguard.benchmark.approval import ExecutionApproval
from fraudguard.benchmark.disk_temporal import SourceWindowConfig
from fraudguard.benchmark.pipeline import BoostingRunConfig
from fraudguard.datasets.manifest import DatasetManifest, sha256_file

Family = Literal["xgboost", "lightgbm"]


class ModelFoldPair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    fold: int = Field(ge=1, le=5)
    family: Family


COMPLETED_PAIRS = tuple(ModelFoldPair(fold=fold, family=family)
                        for fold in (1, 2) for family in ("xgboost", "lightgbm"))
REMAINING_PAIRS = tuple(ModelFoldPair(fold=fold, family=family)
                        for fold in (3, 4, 5) for family in ("xgboost", "lightgbm"))


def _valid_sha(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


class FileFingerprint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    bytes: int = Field(ge=1)
    sha256: str

    @model_validator(mode="after")
    def validate_hash(self) -> "FileFingerprint":
        if not _valid_sha(self.sha256):
            raise ValueError("Invalid checkpoint artifact hash")
        return self


class RecoveryCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["1"]
    status: Literal["INCOMPLETE_VERIFIED_NOT_APPROVED"]
    original_run_id: str
    original_execution_id: str
    original_worker_pid: int = Field(ge=1)
    original_code_revision: str
    original_approval_sha256: str
    dataset_id: Literal["paysim-v2"]
    source_file_sha256: str
    expected_source_rows: int = Field(ge=1)
    dataset_manifest_id: str
    split_config_id: str
    model_config_ids: dict[Family, str]
    record_fingerprint: str
    exclusion_fingerprint: str
    temporal_plan_identity: str
    completed_pairs: tuple[ModelFoldPair, ...]
    files: dict[str, FileFingerprint]
    lock: FileFingerprint
    controller_incomplete: FileFingerprint
    research_incomplete: FileFingerprint

    @model_validator(mode="after")
    def validate_scope(self) -> "RecoveryCheckpoint":
        hashes = (self.original_approval_sha256, self.source_file_sha256,
                  self.dataset_manifest_id, self.split_config_id,
                  self.record_fingerprint, self.exclusion_fingerprint,
                  self.temporal_plan_identity, *self.model_config_ids.values())
        required = {"features.sqlite3", *(f"fold-{fold}/preprocessing.json"
                  for fold in (1, 2))}
        for pair in COMPLETED_PAIRS:
            suffix = ".json" if pair.family == "xgboost" else ".txt"
            required.update((f"fold-{pair.fold}/{pair.family}{suffix}",
                             f"fold-{pair.fold}/{pair.family}-result.json",
                             f"fold-{pair.fold}/{pair.family}-outer-validation.jsonl"))
        if (len(self.original_code_revision) != 40
            or any(char not in "0123456789abcdef"
                   for char in self.original_code_revision)
            or any(not _valid_sha(value) for value in hashes)
            or self.original_run_id != "paysim_owner_20261225T183911Z_456c4cb5"
            or len(self.original_execution_id) != 32
            or set(self.model_config_ids) != {"xgboost", "lightgbm"}
            or self.completed_pairs != COMPLETED_PAIRS
            or set(self.files) != required):
            raise ValueError("Incompatible or incomplete PaySim checkpoint")
        return self


class RecoveryExecutionApproval(ExecutionApproval):
    """A new external exact-SHA record; the original approval cannot authorize recovery."""

    recovery_version: Literal["1"]
    original_code_revision: str
    original_approval_sha256: str
    original_run_id: str
    original_execution_id: str
    checkpoint_manifest_sha256: str
    completed_pairs: tuple[ModelFoldPair, ...]
    remaining_pairs: tuple[ModelFoldPair, ...]
    max_aggregate_rss_mb: int
    min_initial_available_ram_mb: int
    min_available_ram_mb: int
    max_total_seconds: int
    max_supervision_gap_seconds: int
    owner_recovery_reference: str

    @model_validator(mode="after")
    def validate_recovery_scope(self) -> "RecoveryExecutionApproval":
        if (self.dataset_id != "paysim-v2"
            or self.completed_pairs != COMPLETED_PAIRS
            or self.remaining_pairs != REMAINING_PAIRS
            or self.code_revision == self.original_code_revision
            or len(self.original_code_revision) != 40
            or any(char not in "0123456789abcdef"
                   for char in self.original_code_revision)
            or not _valid_sha(self.original_approval_sha256)
            or not _valid_sha(self.checkpoint_manifest_sha256)
            or self.original_run_id != "paysim_owner_20261225T183911Z_456c4cb5"
            or len(self.original_execution_id) != 32
            or not self.owner_recovery_reference.strip()
            or self.max_rss_mb != 4096 or self.max_scratch_mb != 16384
            or self.max_training_seconds != 900 or self.max_workers != 2
            or (self.max_aggregate_rss_mb, self.min_initial_available_ram_mb,
                self.min_available_ram_mb, self.max_total_seconds,
                self.max_supervision_gap_seconds) != (5120, 6144, 1024, 14400, 30)
            or not self.private_local_execution or self.kaggle_private_execution):
            raise ValueError("Unapproved six-fit PaySim recovery scope")
        return self


def recovery_pair_action(fold: int, family: Family,
                         approval: RecoveryExecutionApproval) -> Literal["REUSE", "FIT"]:
    """Restrict execution to the four verified and six newly authorized pairs."""
    pair = ModelFoldPair(fold=fold, family=family)
    if pair in approval.completed_pairs:
        return "REUSE"
    if pair in approval.remaining_pairs:
        return "FIT"
    raise PermissionError("Model/fold pair is outside approved recovery scope")


def load_recovery_approval(path: Path, *, expected_sha256: str,
                           manifest: DatasetManifest, windows: SourceWindowConfig,
                           configs: dict[str, BoostingRunConfig], code_revision: str,
                           checkpoint_sha256: str) -> RecoveryExecutionApproval:
    """Require an independently supplied digest for the exact new revision."""
    if not _valid_sha(expected_sha256):
        raise PermissionError("Independent recovery approval digest required")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PermissionError("Recovery approval digest mismatch")
    approval = RecoveryExecutionApproval.model_validate_json(raw)
    if (manifest.license_review != "APPROVED"
        or approval.code_revision != code_revision
        or approval.dataset_manifest_id != manifest.identity
        or approval.source_file_sha256 != windows.source_file_sha256
        or approval.expected_source_rows != windows.expected_source_rows
        or approval.split_config_id != windows.identity
        or approval.model_config_ids != {name: config.identity
                                         for name, config in configs.items()}
        or approval.checkpoint_manifest_sha256 != checkpoint_sha256):
        raise PermissionError("Recovery approval identity mismatch")
    return approval


def validate_recovery_checkpoint(root: Path, checkpoint_path: Path,
                                 approval: RecoveryExecutionApproval,
                                 *, process_exists=None,
                                 related_process_commands=None) -> RecoveryCheckpoint:
    """Verify all original evidence without changing its stale lock or markers."""
    if process_exists is None:
        import psutil

        process_exists = psutil.pid_exists
    if sha256_file(checkpoint_path) != approval.checkpoint_manifest_sha256:
        raise PermissionError("Recovery checkpoint digest mismatch")
    checkpoint = RecoveryCheckpoint.model_validate_json(checkpoint_path.read_bytes())
    if (checkpoint.original_code_revision != approval.original_code_revision
        or checkpoint.original_approval_sha256 != approval.original_approval_sha256
        or checkpoint.original_run_id != approval.original_run_id
        or checkpoint.original_execution_id != approval.original_execution_id
        or checkpoint.completed_pairs != approval.completed_pairs
        or checkpoint.source_file_sha256 != approval.source_file_sha256
        or checkpoint.dataset_manifest_id != approval.dataset_manifest_id
        or checkpoint.split_config_id != approval.split_config_id
        or checkpoint.model_config_ids != approval.model_config_ids):
        raise PermissionError("Recovery checkpoint identity mismatch")
    original_approval = root.parent / "PAYSIM_ExecutionApproval_OWNER_REVIEW_5099e7c.json"
    if (not original_approval.is_file()
        or sha256_file(original_approval) != checkpoint.original_approval_sha256
        or ExecutionApproval.model_validate_json(original_approval.read_bytes())
            .code_revision != checkpoint.original_code_revision):
        raise PermissionError("Original owner approval is absent or altered")
    old_run = root / "data/experiments" / checkpoint.original_run_id
    old_research = old_run / "research"
    lock = (root / "data/experiments/.locks" /
            f"paysim-v2-{checkpoint.source_file_sha256}.lock")
    def same(path: Path, fingerprint: FileFingerprint) -> bool:
        return (path.is_file() and path.stat().st_size == fingerprint.bytes
                and sha256_file(path) == fingerprint.sha256)

    if (process_exists(checkpoint.original_worker_pid)
        or not same(lock, checkpoint.lock)
        or not same(old_run / "INCOMPLETE_CONTROLLER",
                    checkpoint.controller_incomplete)
        or not same(old_research / "INCOMPLETE_RUN", checkpoint.research_incomplete)
        or (old_research / "research-report.json").exists()):
        raise PermissionError("Original run is active, altered or promoted")
    if related_process_commands is None:
        import psutil

        def related_process_commands():
            for process in psutil.process_iter(["cmdline"]):
                try:
                    yield process.info["cmdline"] or ()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
    if any(checkpoint.original_run_id in arg
           for command in related_process_commands() for arg in command):
        raise PermissionError("Original run still has a related process")
    lock_data = json.loads(lock.read_text(encoding="utf-8"))
    if (lock_data.get("execution_id") != checkpoint.original_execution_id
        or lock_data.get("pid") != checkpoint.original_worker_pid
        or lock_data.get("output_dir") != str(old_research)):
        raise PermissionError("Stale lock does not bind the original execution")
    if any(not same(old_research / name, fingerprint)
           for name, fingerprint in checkpoint.files.items()):
        raise PermissionError("Original completed artifact changed")
    database = old_research / "features.sqlite3"
    with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        if (db.execute("PRAGMA quick_check").fetchone() != ("ok",)
            or db.execute("SELECT COUNT(*) FROM record_meta").fetchone()[0]
                != checkpoint.expected_source_rows
            or db.execute("SELECT COUNT(*) FROM exclusion_row").fetchone()[0] != 0
            or db.execute("SELECT dataset_id, source_sha256 FROM source_provenance")
                .fetchall() != [("paysim-v2", checkpoint.source_file_sha256)]):
            raise PermissionError("Original feature store integrity failed")
    return checkpoint


def validate_consolidated_folds(folds: list[dict], *, completed: tuple[ModelFoldPair, ...],
                                remaining: tuple[ModelFoldPair, ...]) -> None:
    """Publish only five ordered folds and exactly four reused plus six new models."""
    if len(folds) != 5 or tuple(item.get("number") for item in folds) != (1, 2, 3, 4, 5):
        raise ValueError("Incomplete five-fold recovery report")
    observed = []
    for fold in folds:
        if set(fold.get("models", {})) != {"xgboost", "lightgbm"}:
            raise ValueError("Recovery fold is missing a model")
        for family, report in fold["models"].items():
            observed.append((fold["number"], family, report.get("provenance")))
    expected = {(pair.fold, pair.family, "ORIGINAL_VERIFIED") for pair in completed}
    expected.update((pair.fold, pair.family, "RECOVERY_NEW_FIT") for pair in remaining)
    if len(observed) != 10 or set(observed) != expected:
        raise ValueError("Recovery fit provenance or pair scope mismatch")
