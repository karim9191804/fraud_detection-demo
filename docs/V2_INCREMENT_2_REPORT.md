# Increment 2 delivery report

Status: IMPLEMENTED and locally TESTED; GitHub PR and CI status are recorded in the final owner handoff. This document intentionally does not embed its own commit SHA.

Implemented: versioned Pydantic transaction contract, exact signed money semantics, timezone-aware UTC normalization, tenant-scoped identifiers, conditional transaction context, safe data quality results, generic configurable adapter, adapter registry, and inactive Swiss template. No scoring route or readiness behavior was changed. V1 remains historical reference only.

Independent-review hardening: shared strict decimal parser and configurable safety bounds; complete event timestamp requirement, lexical UTC offset validation, and overflow-safe UTC normalization; strict rejection of future-dated events; enforced optional `error`/`omit` policies; protected adapter configuration snapshot and stable `config_id`; outgoing-only transfer semantics clarified. Incoming transfers require a separate contract revision and are rejected in v1. Ruff configuration now includes the contract tests.

Dependency change: `tzdata==2026.6` added for portable IANA timezone/DST validation on Windows; direct and transitive foundation pins updated. No datasets, model artifacts, or bank data were added.

Local validation after final offset correction: 159 V2 tests passed, including 57 foundation tests; one upstream Starlette/AnyIO deprecation warning remains. Ruff passed and its configured discovery included both `tests/v2_contract` test files. Compilation and `pip check` passed; `/health` returned 200 and `/ready` returned 503. Before merge, PR must target `v2/swiss-banking` and pass all required GitHub checks at its latest head SHA. The exact CI-tested SHA belongs in GitHub Actions and the final owner handoff, not in this self-referential report.

Limitations: no Swiss institution schema is confirmed; no bank-specific adapter is active; scheduled future events and incoming transfers are unsupported in v1; ISO currency/country code membership is not fully validated; external API scoring, feature engineering, history, AML rules, GNN, training, and deployment are deferred. Version-only dependency locks do not pin artifact hashes. A basic changed-file secret-pattern check is not a comprehensive security audit.

Merge recommendation is conditional on successful CI and owner review. Do not begin Increment 3 without explicit approval.
