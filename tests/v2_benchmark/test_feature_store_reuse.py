"""Completed PaySim stores can be reused only with verified read-only evidence."""

import json
import sqlite3
from pathlib import Path

import pytest

from fraudguard.benchmark import feature_store_reuse as reuse
from fraudguard.benchmark.contracts import HEADERS, adapt_row
from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.paysim_quality import EXPERIMENT_ID
from fraudguard.benchmark.scalable import ScalableFeatureConfig
from fraudguard.datasets.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = "a" * 64


def _record(row: int, step: int, origin: str = "A", destination: str = "B"):
    values = (str(step), "TRANSFER", "10", origin, "0", "0", destination,
              "0", "0", "0", "0")
    return adapt_row("paysim-v2", HEADERS["paysim-v2"], values, SOURCE_SHA, row)


@pytest.fixture
def completed_store(tmp_path, monkeypatch):
    preflight = tmp_path / "paysim_quality_preflight_20261228T102545Z"
    preflight.mkdir()
    rows = (_record(2, 1), _record(3, 1), _record(4, 2),
            _record(5, 2, "C", "D"), _record(6, 26), _record(7, 27))
    path = preflight / "features.sqlite3"
    with IndexedFeatureStore(path, "paysim-v2", SOURCE_SHA) as store:
        receipt = store.ingest(rows, ScalableFeatureConfig(
            "paysim-v2", SOURCE_SHA, source_is_ordered=True,
            feature_set_id="paysim-quality-v2",
        ), expected_source_rows=len(rows))
        fresh = {row.source_row: store.get(row.source_row) for row in rows}
        support = store.bucket_support()
    report = {
        "scope": "FULL_SOURCE_QUALITY_PREFLIGHT_NO_FIT_NO_HOLDOUT_SCORING",
        "experiment_id": EXPERIMENT_ID, "source_sha256": SOURCE_SHA,
        "source_rows": len(rows), "accepted_rows": len(rows),
        "excluded_rows": 0, "folds": 5, "holdout_sealed": True,
        "feature_store_bytes": path.stat().st_size,
        "record_fingerprint": receipt.record_fingerprint,
    }
    (preflight / "preflight-result.json").write_text(json.dumps(report))
    (preflight / "resource-result.json").write_text(json.dumps({
        **report, "total_preflight_seconds": 2.0,
        "aggregate_peak_rss_bytes": 10000, "peak_scratch_bytes": 10000,
    }))
    (preflight / "resource-trace.jsonl").write_text(
        json.dumps({"elapsed_seconds": 0, "available_physical_ram_bytes":
                    7 * 1024**3, "sample_gap_seconds": 0,
                    "process_tree_rss_bytes": 5000, "scratch_bytes": 5000}) + "\n" +
        json.dumps({"elapsed_seconds": 2, "available_physical_ram_bytes":
                    7 * 1024**3, "sample_gap_seconds": 2,
                    "process_tree_rss_bytes": 6000, "scratch_bytes": 6000}) + "\n" +
        json.dumps({"event": "FINAL", "elapsed_seconds": 2,
                    "available_physical_ram_bytes": 7 * 1024**3,
                    "peak_process_tree_rss_bytes": 10000,
                    "scratch_bytes": 6000}) + "\n"
    )
    for name, target in (
        ("features.sqlite3", "EXPECTED_STORE_SHA256"),
        ("preflight-result.json", "EXPECTED_REPORT_SHA256"),
        ("resource-result.json", "EXPECTED_RESOURCE_SHA256"),
        ("resource-trace.jsonl", "EXPECTED_TRACE_SHA256"),
    ):
        monkeypatch.setattr(reuse, target, sha256_file(preflight / name))
    class Windows:
        source_file_sha256 = SOURCE_SHA
        expected_source_rows = len(rows)
        identity = "b" * 64
    monkeypatch.setattr(reuse, "load_candidate_window_profile",
                        lambda _path: Windows)
    original_code = reuse._code_fingerprints
    monkeypatch.setattr(reuse, "_code_fingerprints",
                        lambda root, revision=None: original_code(root))
    evidence = reuse.certify_completed_preflight(preflight, ROOT)
    return preflight, evidence, fresh, support


def _open(completed_store, **overrides):
    preflight, evidence, _, _ = completed_store
    return reuse.open_verified_paysim_store(
        evidence, expected_sha256=sha256_file(evidence), root=ROOT,
        source_sha256=overrides.get("source_sha256", SOURCE_SHA),
        temporal_config_id=overrides.get("temporal_config_id", "b" * 64),
    )


def test_reused_store_matches_fresh_values_and_is_read_only(completed_store):
    preflight, _, fresh, support = completed_store
    before = sha256_file(preflight / "features.sqlite3")
    with _open(completed_store) as store:
        assert store.receipt.accepted_rows == len(fresh)
        assert store.bucket_support() == support
        assert {row: store.get(row) for row in fresh} == fresh
        development_rows = tuple(store.iter_bucket_rows(1, 26))
        assert development_rows == (2, 3, 4, 5, 6)
        assert 7 not in development_rows
        assert dict(store.get(4))["prior_pair_count"] == 2
        assert dict(store.get(6))["prior_origin_count_24_steps"] == 1
        with pytest.raises(RuntimeError, match="not accepting"):
            store.add(None)
        with pytest.raises(sqlite3.OperationalError):
            store._db.execute("DELETE FROM feature_row")
    assert sha256_file(preflight / "features.sqlite3") == before


@pytest.mark.parametrize("change", ("digest", "source", "windows", "store",
                                    "report", "trace", "journal", "incomplete",
                                    "code"))
def test_reuse_rejects_changed_or_incomplete_evidence(completed_store,
                                                       monkeypatch, change):
    preflight, evidence, _, _ = completed_store
    approved_digest = sha256_file(evidence)
    kwargs = {}
    if change == "digest":
        approved_digest = "0" * 64
    elif change == "source":
        kwargs["source_sha256"] = "c" * 64
    elif change == "windows":
        kwargs["temporal_config_id"] = "c" * 64
    elif change == "store":
        with (preflight / "features.sqlite3").open("ab") as output:
            output.write(b"changed")
    elif change == "report":
        (preflight / "preflight-result.json").write_text("{}")
    elif change == "trace":
        (preflight / "resource-trace.jsonl").write_text("{}\n")
    elif change == "journal":
        (preflight / "features.sqlite3-wal").write_bytes(b"pending")
    elif change == "incomplete":
        (preflight / "INCOMPLETE_PREFLIGHT").write_text("incomplete")
    else:
        monkeypatch.setattr(reuse, "_code_fingerprints",
                            lambda _root: {name: "0" * 64 for name in
                                           reuse._code_fingerprints_keys()})
    with pytest.raises((PermissionError, ValueError)):
        reuse.open_verified_paysim_store(
            evidence, expected_sha256=approved_digest, root=ROOT,
            source_sha256=kwargs.get("source_sha256", SOURCE_SHA),
            temporal_config_id=kwargs.get("temporal_config_id", "b" * 64),
        )


def test_supervised_request_preserves_exact_reuse_binding(tmp_path, monkeypatch):
    from fraudguard.benchmark import research_controller

    request = tmp_path / "controller-request.json"
    evidence = tmp_path / "reuse-evidence.json"
    request.write_text(json.dumps({
        "source": str(tmp_path / "source.csv"),
        "approval_path": str(tmp_path / "approval.json"),
        "approval_sha256": "c" * 64,
        "output_dir": str(tmp_path / "output"),
        "nonce": "d" * 64,
        "quality_experiment": True,
        "feature_store_reuse_path": str(evidence),
        "feature_store_reuse_sha256": "e" * 64,
        "quality_recovery_checkpoint_path": None,
    }))
    observed = {}

    def capture(*_args, **kwargs):
        observed.update(kwargs)

    monkeypatch.setattr(research_controller, "execute_approved_research", capture)
    research_controller._child(request)
    assert observed["feature_store_reuse_path"] == evidence
    assert observed["feature_store_reuse_sha256"] == "e" * 64
    assert observed["quality_experiment"] is True
