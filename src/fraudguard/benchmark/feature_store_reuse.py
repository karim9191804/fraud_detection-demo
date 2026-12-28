"""Verify a completed PaySim preflight before opening its feature store read-only."""

import ast
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from fraudguard.benchmark.disk_temporal import load_candidate_window_profile
from fraudguard.benchmark.indexed_store import IndexedFeatureStore, IngestReceipt
from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID, FEATURE_SET_ID
from fraudguard.datasets.manifest import sha256_file

SOURCE_REVISION = "154aa187c8ae97a2bd94e0a31b46fff3bcc5f0b3"
EXPECTED_STORE_SHA256 = "be6ddb61db3bbec29e821abb37c086df246d7d0cd1fcd05568a0143aa81ed74a"
EXPECTED_REPORT_SHA256 = "174b989a76b37bfbc2342817445faca3cac9bc865a98b46fa13986fc6f977f59"
EXPECTED_RESOURCE_SHA256 = "9625627299f27bafad23dd46aa9f39dfec2bb7ff8304e644cd8d7c6c7b4713f0"
EXPECTED_TRACE_SHA256 = "94746431185b5b13f1a122d403a984ddd25c08ea5de42d98ee9d808ac08f0bec"
SOURCE_FILES = (
    "src/fraudguard/benchmark/contracts.py",
    "src/fraudguard/benchmark/scalable.py",
    "src/fraudguard/benchmark/paysim_quality.py",
    "src/fraudguard/benchmark/disk_temporal.py",
    "src/fraudguard/benchmark/preprocessing.py",
    "src/fraudguard/benchmark/matrix_store.py",
    "configs/benchmark/windows/paysim.v1.json",
)
SOURCE_FUNCTIONS = {
    "src/fraudguard/benchmark/indexed_store.py": (
        "_bucket", "_update_fingerprint", "IndexedFeatureStore.add",
        "IndexedFeatureStore.ingest", "IndexedFeatureStore.get",
        "IndexedFeatureStore.bucket_support",
        "IndexedFeatureStore.iter_bucket_rows",
        "IndexedFeatureStore.label_for_row",
        "IndexedFeatureStore.iter_bucket_metadata",
    ),
    "src/fraudguard/benchmark/approved_pipeline.py": ("_source_rows",),
}
TABLE_COLUMNS = {
    "feature_row": ("source_row", "values_json"),
    "exclusion_row": ("source_row", "reason"),
    "source_provenance": ("dataset_id", "source_sha256"),
    "feature_schema": ("feature_set_id",),
    "record_meta": ("source_row", "source_bin", "bucket", "label",
                    "origin", "destination", "ingest_order"),
}


def _sha(value: str, length: int = 64) -> bool:
    return type(value) is str and len(value) == length and all(
        char in "0123456789abcdef" for char in value
    )


class ReuseEvidence(BaseModel):
    """Private sidecar bound by its independently supplied approval digest."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["1"]
    preflight_revision: str
    source_sha256: str
    experiment_id: str
    feature_set_id: Literal["paysim-quality-v2"]
    temporal_config_id: str
    accepted_rows: int
    record_fingerprint: str
    exclusion_fingerprint: str
    store_bytes: int
    store_sha256: str
    schema_sha256: str
    preflight_result_sha256: str
    resource_result_sha256: str
    resource_trace_sha256: str
    feature_code_sha256: dict[str, str]

    @model_validator(mode="after")
    def validate_evidence(self) -> "ReuseEvidence":
        hashes = (self.source_sha256, self.experiment_id, self.temporal_config_id,
                  self.record_fingerprint, self.exclusion_fingerprint,
                  self.store_sha256, self.schema_sha256,
                  self.preflight_result_sha256, self.resource_result_sha256,
                  self.resource_trace_sha256, *self.feature_code_sha256.values())
        if (not _sha(self.preflight_revision, 40)
            or any(not _sha(item) for item in hashes)
            or self.accepted_rows < 1 or self.store_bytes < 1
            or set(self.feature_code_sha256) != set(_code_fingerprints_keys())):
            raise ValueError("Invalid feature-store reuse evidence")
        return self


def _ast_digest(source: bytes, name: str) -> str:
    tree = ast.parse(source)
    parts = name.split(".")
    nodes = tree.body
    for part in parts:
        found = next((node for node in nodes
                      if isinstance(node, ast.ClassDef | ast.FunctionDef |
                                    ast.AsyncFunctionDef)
                      and node.name == part), None)
        if found is None:
            raise ValueError("Feature-generation function missing")
        nodes = found.body
    return hashlib.sha256(ast.dump(found, include_attributes=False).encode()).hexdigest()


def _code_fingerprints_keys() -> tuple[str, ...]:
    return (*SOURCE_FILES, *(f"{path}:{name}" for path, names in
                             SOURCE_FUNCTIONS.items() for name in names))


def _code_fingerprints(root: Path, *, revision: str | None = None) -> dict[str, str]:
    result = {}
    for relative in (*SOURCE_FILES, *SOURCE_FUNCTIONS):
        content = ((root / relative).read_bytes() if revision is None else
                   subprocess.check_output(["git", "show", f"{revision}:{relative}"],
                                           cwd=root))
        if relative in SOURCE_FILES:
            result[relative] = hashlib.sha256(content).hexdigest()
        for name in SOURCE_FUNCTIONS.get(relative, ()):
            result[f"{relative}:{name}"] = _ast_digest(content, name)
    return result


def _files(preflight: Path) -> tuple[Path, Path, Path, Path]:
    if preflight.is_symlink() or preflight.name != "paysim_quality_preflight_20261228T102545Z":
        raise PermissionError("Unexpected completed preflight directory")
    return (preflight / "features.sqlite3", preflight / "preflight-result.json",
            preflight / "resource-result.json", preflight / "resource-trace.jsonl")


def _preflight(preflight: Path, root: Path) -> tuple[dict, str, dict]:
    store, report_path, resource_path, trace_path = _files(preflight)
    if (not all(path.is_file() and not path.is_symlink() for path in
                (store, report_path, resource_path, trace_path))
        or (preflight / "INCOMPLETE_PREFLIGHT").exists()
        or any((preflight / f"features.sqlite3{suffix}").exists()
               for suffix in ("-journal", "-wal", "-shm"))):
        raise PermissionError("Preflight store is incomplete or not finalized")
    if (sha256_file(report_path) != EXPECTED_REPORT_SHA256
        or sha256_file(resource_path) != EXPECTED_RESOURCE_SHA256
        or sha256_file(trace_path) != EXPECTED_TRACE_SHA256):
        raise PermissionError("Completed preflight evidence fingerprint changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    resource = json.loads(resource_path.read_text(encoding="utf-8"))
    windows = load_candidate_window_profile(
        root / "configs/benchmark/windows/paysim.v1.json")
    if (report.get("scope") != "FULL_SOURCE_QUALITY_PREFLIGHT_NO_FIT_NO_HOLDOUT_SCORING"
        or report.get("experiment_id") != EXPERIMENT_ID
        or report.get("source_sha256") != windows.source_file_sha256
        or report.get("source_rows") != windows.expected_source_rows
        or report.get("accepted_rows") != windows.expected_source_rows
        or report.get("excluded_rows") != 0
        or report.get("folds") != 5
        or report.get("holdout_sealed") is not True
        or report.get("feature_store_bytes") != store.stat().st_size
        or any(resource.get(key) != report.get(key) for key in
               ("experiment_id", "source_sha256", "source_rows",
                "accepted_rows", "excluded_rows", "record_fingerprint",
                "holdout_sealed", "folds"))
        or resource.get("total_preflight_seconds", 14401) > 14400
        or resource.get("aggregate_peak_rss_bytes", 5368709121) > 5120 * 1048576
        or resource.get("peak_scratch_bytes", 17179869185) > 16384 * 1048576):
        raise PermissionError("Preflight evidence does not match the approved source")
    first = last = None
    maximum_gap = 0.0
    minimum_ram = float("inf")
    peak_rss = peak_scratch = 0
    previous_elapsed = -1.0
    final_events = 0
    try:
        with trace_path.open(encoding="utf-8") as trace:
            for line in trace:
                item = json.loads(line)
                if first is None:
                    first = item
                if item["elapsed_seconds"] < previous_elapsed:
                    raise ValueError("Nonmonotonic supervision trace")
                previous_elapsed = item["elapsed_seconds"]
                if item.get("event") == "FINAL":
                    final_events += 1
                elif final_events:
                    raise ValueError("Supervision sample follows final event")
                last = item
                if item.get("event") != "FINAL":
                    maximum_gap = max(maximum_gap, item["sample_gap_seconds"])
                    peak_rss = max(peak_rss, item["process_tree_rss_bytes"])
                minimum_ram = min(minimum_ram, item["available_physical_ram_bytes"])
                peak_scratch = max(peak_scratch, item["scratch_bytes"])
    except (KeyError, TypeError, ValueError) as error:
        raise PermissionError("Malformed preflight resource trace") from error
    if (first is None or last is None or final_events != 1
        or last.get("event") != "FINAL"
        or first["available_physical_ram_bytes"] < 6144 * 1048576
        or minimum_ram < 1024 * 1048576 or maximum_gap > 30
        or peak_rss > resource["aggregate_peak_rss_bytes"]
        or peak_scratch > resource["peak_scratch_bytes"]
        or last.get("peak_process_tree_rss_bytes") !=
        resource["aggregate_peak_rss_bytes"]
        or abs(last["elapsed_seconds"] - resource["total_preflight_seconds"]) > 1):
        raise PermissionError("Preflight resource supervision is incomplete")
    return report, windows.identity, resource


def _verify_database(path: Path, source_sha: str, expected_rows: int,
                     expected_fingerprint: str) -> str:
    """Verify schema, integrity and the complete ordered ingestion fingerprint."""
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise PermissionError("Feature Store SQLite integrity check failed")
        for table, expected in TABLE_COLUMNS.items():
            actual = tuple(row[1] for row in db.execute(f"PRAGMA table_info({table})"))
            if actual != expected:
                raise PermissionError("Feature Store schema mismatch")
        schema = tuple(sorted((name, sql) for name, sql in db.execute(
            "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")))
        schema_sha = hashlib.sha256(json.dumps(schema, separators=(",", ":"))
                                    .encode()).hexdigest()
        if (db.execute("SELECT dataset_id, source_sha256 FROM source_provenance")
            .fetchall() != [("paysim-v2", source_sha)]
            or db.execute("SELECT feature_set_id FROM feature_schema").fetchall()
            != [(FEATURE_SET_ID,)]
            or db.execute("SELECT COUNT(*), MIN(source_row), MAX(source_row) "
                          "FROM feature_row").fetchone() !=
            (expected_rows, 2, expected_rows + 1)
            or db.execute("SELECT COUNT(*) FROM exclusion_row").fetchone()[0] != 0):
            raise PermissionError("Feature Store provenance or row count mismatch")
        digest = hashlib.sha256(b"[")
        count = 0
        for source_row, source_bin, label, ingest_order in db.execute(
            "SELECT source_row, source_bin, label, ingest_order "
            "FROM record_meta ORDER BY ingest_order"
        ):
            if (ingest_order != count or type(source_row) is not int
                or source_row < 2 or source_row > expected_rows + 1
                or type(label) is not int or label not in (0, 1)):
                raise PermissionError("Feature Store record ordering mismatch")
            if count:
                digest.update(b",")
            value = (("paysim-v2", source_sha, source_row), source_bin, label)
            digest.update(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode())
            count += 1
        digest.update(b"]")
        if count != expected_rows or digest.hexdigest() != expected_fingerprint:
            raise PermissionError("Feature Store record fingerprint mismatch")
    return schema_sha


def certify_completed_preflight(preflight: Path, root: Path, *,
                                revision: str = SOURCE_REVISION) -> Path:
    """Create one private evidence sidecar; never change the completed store."""
    if not _sha(revision, 40):
        raise ValueError("Invalid preflight revision")
    report, config_id, _ = _preflight(preflight, root)
    current_code = _code_fingerprints(root)
    if current_code != _code_fingerprints(root, revision=revision):
        raise PermissionError("Feature-generation code changed since preflight")
    store, report_path, resource_path, trace_path = _files(preflight)
    before = store.stat()
    store_sha = sha256_file(store)
    if store_sha != EXPECTED_STORE_SHA256:
        raise PermissionError("Completed Feature Store artifact changed")
    schema_sha = _verify_database(store, report["source_sha256"],
                                  report["accepted_rows"],
                                  report["record_fingerprint"])
    if (store.stat().st_size != before.st_size
        or store.stat().st_mtime_ns != before.st_mtime_ns
        or sha256_file(store) != store_sha):
        raise PermissionError("Feature Store changed during verification")
    evidence = ReuseEvidence(
        version="1", preflight_revision=revision,
        source_sha256=report["source_sha256"], experiment_id=EXPERIMENT_ID,
        feature_set_id=FEATURE_SET_ID, temporal_config_id=config_id,
        accepted_rows=report["accepted_rows"],
        record_fingerprint=report["record_fingerprint"],
        exclusion_fingerprint=hashlib.sha256(b"[]").hexdigest(),
        store_bytes=before.st_size, store_sha256=store_sha,
        schema_sha256=schema_sha,
        preflight_result_sha256=sha256_file(report_path),
        resource_result_sha256=sha256_file(resource_path),
        resource_trace_sha256=sha256_file(trace_path),
        feature_code_sha256=current_code,
    )
    destination = preflight / "reuse-evidence.json"
    with destination.open("x", encoding="utf-8") as output:
        output.write(evidence.model_dump_json(indent=2) + "\n")
    return destination


def open_verified_paysim_store(evidence_path: Path, *, expected_sha256: str,
                               root: Path, source_sha256: str,
                               temporal_config_id: str) -> IndexedFeatureStore:
    """Fail closed before returning a read-only handle to a finalized store."""
    if (not _sha(expected_sha256) or evidence_path.name != "reuse-evidence.json"
        or evidence_path.is_symlink() or not evidence_path.is_file()
        or sha256_file(evidence_path) != expected_sha256):
        raise PermissionError("Approved feature-store evidence digest mismatch")
    evidence = ReuseEvidence.model_validate_json(evidence_path.read_bytes())
    preflight = evidence_path.parent
    report, config_id, _ = _preflight(preflight, root)
    store, report_path, resource_path, trace_path = _files(preflight)
    if (evidence.preflight_revision != SOURCE_REVISION
        or evidence.source_sha256 != source_sha256
        or evidence.experiment_id != EXPERIMENT_ID
        or evidence.temporal_config_id != temporal_config_id
        or evidence.temporal_config_id != config_id
        or evidence.accepted_rows != report["accepted_rows"]
        or evidence.record_fingerprint != report["record_fingerprint"]
        or evidence.exclusion_fingerprint != hashlib.sha256(b"[]").hexdigest()
        or evidence.store_bytes != store.stat().st_size
        or evidence.store_sha256 != EXPECTED_STORE_SHA256
        or evidence.feature_code_sha256 != _code_fingerprints(root)
        or evidence.preflight_result_sha256 != sha256_file(report_path)
        or evidence.resource_result_sha256 != sha256_file(resource_path)
        or evidence.resource_trace_sha256 != sha256_file(trace_path)):
        raise PermissionError("Feature Store or preflight provenance mismatch")
    before = store.stat()
    if sha256_file(store) != evidence.store_sha256:
        raise PermissionError("Feature Store artifact fingerprint mismatch")
    schema = _verify_database(store, source_sha256, evidence.accepted_rows,
                              evidence.record_fingerprint)
    if (schema != evidence.schema_sha256
        or store.stat().st_size != before.st_size
        or store.stat().st_mtime_ns != before.st_mtime_ns
        or sha256_file(store) != evidence.store_sha256):
        raise PermissionError("Feature Store changed during read-only validation")
    receipt = IngestReceipt("paysim-v2", source_sha256, evidence.accepted_rows,
                            0, evidence.accepted_rows,
                            evidence.record_fingerprint,
                            evidence.exclusion_fingerprint,
                            feature_set_id=FEATURE_SET_ID)
    return IndexedFeatureStore._open_readonly_unchecked(store, receipt)
