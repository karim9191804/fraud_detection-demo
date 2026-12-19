# Increment 1 acceptance report

Status: HARDENED AND LOCALLY TESTED; PR #5 remains open and unmerged, awaiting owner review. No deployment was performed.

## Implemented

- Isolated `fraudguard` package and explicit scoring availability contract. Raw string or unknown statuses, invalid model versions, booleans, non-numeric, non-finite, and out-of-range probabilities are rejected.
- Versioned environment configuration with the same validation on direct construction and environment loading; empty service names are rejected.
- Minimal FastAPI health and readiness application. Readiness reports unavailable while no scoring route exists.
- V2 foundation CI workflow with Python 3.11, nested feature branch coverage, lint, mandatory tests, compilation, `pip check`, and a tracked local configuration path check.

## Not migrated

No V1 components or model artifacts were copied into the V2 runtime. Migration candidates and provenance are in `V2_MIGRATION_PLAN.md`.

## Local validation

Python 3.11.9 in the existing `.venv`: 57 tests passed, including API `/health` HTTP 200 and `/ready` HTTP 503. Ruff, compilation, and `pip check` passed. One deprecation warning originates in the Starlette/AnyIO test dependency. Direct project pins (six) match the lock, which has 20 exact-version entries; the V1 CI HTTPX pin agrees with the V2 test dependency.

## CI evidence and remaining gates

- Phase 1A and Phase 1B: all 27 deliverables reviewed read-only. The five CSVs were parsed in full: 1,407 feature catalog rows, 633 effective registry rows, 126 feature disposition rows, 21 component matrix rows, and 24 proposed Swiss bank data rows.
- Exact transitive versions are recorded in `requirements-foundation.lock`; artifact hashes are not pinned. This is version locking, not artifact integrity verification. The broader V1 `requirements-ci.txt` is not a full lock and may resolve other transitive versions independently.
- Initial PR CI: V2 foundation checks passed on branch push and PR. Legacy V1 validation failed during collection after unbounded dependencies resolved to torch 2.16.0+cpu and torch-geometric 2.8.1; PyG imported `torch.jit.script`, which was unavailable. `requirements-ci.txt` now pins a compatible historical pair; rerun pending.
- Second PR CI: V1 dependency pair allowed test collection and 65 tests passed, but the new V2 HTTP test failed in the V1 workflow because `httpx` was absent from its separate dependency file. Added the test client dependency there.
- Prior CI baseline for code revision `a687a406dd8bc534242d12ee8bd6606315c17c49`: V2 foundation jobs passed on push and PR; the public V1 validation job passed its full pytest suite and standalone scripts. The current hardening revision is the head commit of PR `https://github.com/karim9191804/fraud_detection-demo/pull/5`; its immutable SHA and final check results are recorded in GitHub Actions and the owner handoff. This report deliberately does not embed its own commit SHA.
- The tracked-file path check only detects named local configuration files committed to Git. It does not scan all contents, history, or dependencies for secrets. Changed files receive a basic accidental-sensitive-information review before push; no comprehensive security audit is claimed.
- PR review and merge remain pending. Merge requires authorized review; `main` must remain unchanged.
- No staging deployment target exists, so CD is DEFERRED.

## Increment 2 recommendation

NO-GO for Increment 2 until PR review and explicit approval. The foundation itself is ready for review.
