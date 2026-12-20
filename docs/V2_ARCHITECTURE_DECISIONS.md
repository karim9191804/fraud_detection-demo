# V2 foundation architecture decisions

Status: IMPLEMENTED in Increment 1 unless stated otherwise.

1. **Package isolation.** New code lives in `src/fraudguard`; historical `src/api`, `src/production`, and `src/models` remain V1 reference code. No V1 runtime or checkpoint is imported by the V2 package.
2. **No prediction without a validated route.** `/ready` returns HTTP 503. `ScoreResult` represents unavailable scoring explicitly. Raw string statuses are rejected; scored results require a non-empty model version and finite numeric probability. An operational decision, transaction acceptance, or AML conclusion is outside this increment.
3. **Versioned interfaces.** Configuration and scoring contracts have independent version identifiers. `Settings` validates both direct construction and environment loading through `__post_init__`. The canonical bank transaction contract is DEFERRED to Increment 2.
4. **Dependency scope.** Only FastAPI, Pydantic, Uvicorn, HTTPX for testing, Pytest, and Ruff are declared for the foundation. Direct versions are pinned in `pyproject.toml`; transitive versions are recorded in `requirements-foundation.lock`. Supported Python is 3.11, the version exercised in CI. The lock fixes versions but not artifact hashes, so it does not prove byte-identical or supply-chain-verified installations. `requirements-ci.txt` remains a separate, broader V1 test dependency set with compatible PyTorch/PyG pins.
5. **CI separation.** V2 has its own workflow and test directory. It runs on current and nested `feature/` branches and PRs into `v2/swiss-banking`. The historical public V1 CI remains present for comparison and regression coverage. The V2 CI prohibited-path check examines tracked filenames only; it is not a complete secret scan or security audit.
6. **Future boundaries.** Bank adapters, point-in-time features, fraud and AML models, graph intelligence, policies, audit persistence, security controls, RAG, and event streaming are PROPOSED only. Each requires a separate increment and validation.

## Increment 4 evaluation boundary

The implemented V2 path now includes `contracts/evaluation.py` and `evaluation/` for separate outcome labels, fixed UTC forward folds, a frozen out-of-time holdout, overlapping Cold Start cohorts, binary metric contracts and graph snapshot guards. It consumes Increment 3 `FeatureResult` objects and verifies the FeatureSet plus execution configuration identity. This is an offline evaluation protocol; it does not load V1 weights, fit models or change the scoring API. Source-certified coverage, historical mutable status observations, timezone database provenance and real dataset validation remain required before model training. See the seven Increment 4 protocol documents and `V2_ROADMAP.md`.

## Increment 4B data boundary

Schema-2 account postings, immutable lifecycle/label/coverage observations and opt-in timezone-provenance configuration are implemented as reference contracts. `VersionedHistoricalStore` supplies an as-of view to the same v1 Feature Engine; bidirectional v2 postings use a separate view and are not consumed by FeatureSet v1. Graph-edge preparation requires explicit source linkage and never manufactures a missing counterparty. Temporal manifests can bind observation protocol versions and history fingerprints. This does not confirm any real bank mapping, feed completeness, target definition or production readiness. See `BACKWARD_COMPATIBILITY_AND_MIGRATION.md` and the Increment 4B acceptance report.

The desired future flow is bank API to validation, adapter, event processing, features, distinct fraud and AML detectors, graph intelligence, fusion, policy, explanation, response, audit, and expert feedback. This is an architectural target, not an implemented pipeline.

All 27 Phase 1A and Phase 1B audit deliverables were reviewed read-only from `C:/Users/MSI/Desktop/fraudguard_audits/`. The old 114-dimensional fusion contract has only 11 directly calculated inference features, five conditional frequency features, and 98 fallback values. The Phase 1B audit confirms that the 393D, 45D, 13D, 11D, and 377D contracts refer to separate paths. Historical evaluation and public artifacts are not independently validated for V2 use.

## Increment 5 source and evaluation boundary

The candidate schema-2 engine requires a versioned synthetic source-feed binding with separate observation-source and coverage-certifier IDs. Bound assertions and observations are evaluated as-of; unbound observations in the target account invalidate historical aggregates. Relevant economic-transfer groups are checked for contradictory legs before counting, and a stored target must match the incoming posting at the decision cutoff. `BankingFeatureResult` carries binding and coverage evidence for a future manifest. No real bank binding is configured. The current Temporal K-Fold implementation uses schema-1 `CanonicalTransaction` samples; schema-2 fold/training compatibility is not claimed. See `SOURCE_FEED_BINDING_PROTOCOL.md` and `FEATURESET_V2_SPECIFICATION.md`.
