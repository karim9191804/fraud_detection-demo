# V2 foundation architecture decisions

Status: IMPLEMENTED in Increment 1 unless stated otherwise.

1. **Package isolation.** New code lives in `src/fraudguard`; historical `src/api`, `src/production`, and `src/models` remain V1 reference code. No V1 runtime or checkpoint is imported by the V2 package.
2. **No prediction without a validated route.** `/ready` returns HTTP 503. `ScoreResult` represents unavailable scoring explicitly. An operational decision, transaction acceptance, or AML conclusion is outside this increment.
3. **Versioned interfaces.** Configuration and scoring contracts have independent version identifiers. Unknown configuration versions fail at startup. The canonical bank transaction contract is DEFERRED to Increment 2.
4. **Dependency scope.** Only FastAPI, Pydantic, Uvicorn, HTTPX for testing, Pytest, and Ruff are declared for the foundation. Direct versions are pinned in `pyproject.toml`; transitive versions are recorded in `requirements-foundation.lock`. The lock fixes versions but does not yet pin artifact hashes.
5. **CI separation.** V2 has its own workflow and test directory. The historical public V1 CI remains present for comparison and regression coverage.
6. **Future boundaries.** Bank adapters, point-in-time features, fraud and AML models, graph intelligence, policies, audit persistence, security controls, RAG, and event streaming are PROPOSED only. Each requires a separate increment and validation.

The desired future flow is bank API to validation, adapter, event processing, features, distinct fraud and AML detectors, graph intelligence, fusion, policy, explanation, response, audit, and expert feedback. This is an architectural target, not an implemented pipeline.

All 27 Phase 1A and Phase 1B audit deliverables were reviewed read-only from `C:/Users/MSI/Desktop/fraudguard_audits/`. The old 114-dimensional fusion contract has only 11 directly calculated inference features, five conditional frequency features, and 98 fallback values. The Phase 1B audit confirms that the 393D, 45D, 13D, 11D, and 377D contracts refer to separate paths. Historical evaluation and public artifacts are not independently validated for V2 use.
