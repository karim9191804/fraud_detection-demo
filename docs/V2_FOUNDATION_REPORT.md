# Increment 1 acceptance report

Status: IN PROGRESS. This report records observed evidence and remaining gates.

## Implemented

- Isolated `fraudguard` package and explicit scoring availability contract.
- Versioned environment configuration with rejection of unsupported values.
- Minimal FastAPI health and readiness application. Readiness reports unavailable while no scoring route exists.
- V2 foundation CI workflow with lint, tests, compile, and tracked local configuration check.

## Not migrated

No V1 components or model artifacts were copied into the V2 runtime. Migration candidates and provenance are in `V2_MIGRATION_PLAN.md`.

## Local validation

Python 3.11.9 in the existing `.venv`: 8 tests passed, 1 upstream deprecation warning; Ruff passed. V2 source compiled successfully in the initial check. The environment required elevated sandbox access because the WindowsApps launcher was inaccessible in the default sandbox.

## Pending gates

- Phase 1A and Phase 1B: all 27 deliverables reviewed read-only. The five CSVs were parsed in full: 1,407 feature catalog rows, 633 effective registry rows, 126 feature disposition rows, 21 component matrix rows, and 24 proposed Swiss bank data rows.
- Exact transitive versions are recorded in `requirements-foundation.lock`; hashes and Linux installation are pending CI verification.
- Initial PR CI: V2 foundation checks passed on branch push and PR. Legacy V1 validation failed during collection after unbounded dependencies resolved to torch 2.16.0+cpu and torch-geometric 2.8.1; PyG imported `torch.jit.script`, which was unavailable. `requirements-ci.txt` now pins a compatible historical pair; rerun pending.
- Second PR CI: V1 dependency pair allowed test collection and 65 tests passed, but the new V2 HTTP test failed in the V1 workflow because `httpx` was absent from its separate dependency file. Added the test client dependency there; rerun pending.
- Review final diff and tracked paths, commit, push, open a PR, and observe GitHub Actions. GitHub CLI currently reports an invalid token.
- No staging deployment target exists, so CD is DEFERRED.

## Increment 2 recommendation

NO-GO until successful GitHub CI and PR review are complete. Increment 2 must be explicitly approved.
