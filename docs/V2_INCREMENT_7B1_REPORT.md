# Increment 7B.1 acceptance report — scalable preparation, no dataset fitting

Branch: `feature/v2-scalable-training-pipeline`, based on merged 7A integration commit `d3f17573ec6e8f65fd11f6ef45e6a7eaa19017a3`. The final commit, PR URL and exact CI job results belong in the external review handoff after CI, avoiding a recursive SHA mismatch.

## Delivered

- Source-time feature stream with capped external JSONL sort, SQLite-backed entity counts and row-identity checks, explicit invalid-row callback, strictly earlier-bin updates and dataset/file isolation. The quadratic implementation remains a small-fixture parity oracle.
- Fold-specific indexed Cold Start assessment with explicit history availability and ULB account-level unsupported status. Disk-backed feature store and fold-only indexed median/category/scaling fit, plus bounded batch reads and exact transformed-column metadata.
- Three versioned, unapproved temporal profiles and six disabled XGBoost/LightGBM configurations. A deterministic experiment planner enforces chronological class support, independent holdout, training-only class ratios, bounded trials/workers and Average Precision selection. Model execution is restricted to an injected estimator on an explicit synthetic fixture. Logistic Regression remains optional; Random Forest and CatBoost remain compatibility interfaces. GNN is deferred to Increment 8.
- Three regenerated disabled Kaggle templates, a controlled synthetic benchmark script, and the required engine, performance, split, Cold Start, Kaggle and graph handoff documents. The 24 reference and seven candidate banking FeatureSet definitions are unchanged.

The earlier V1 audits' reported model scores are not reused as V2 evidence: the audit reports identify random temporal splits, feature parity gaps and missing training provenance. Public benchmarks remain distinct from bank-grade point-in-time evaluation.

## Validation and measured limits

Final hardening registers accepted and excluded source identities before sorting or ordered emission, so a contradiction fails in either arrival order. Validated feature-store publication now requires a fully consumed, contiguous source stream and a receipt tied to the temporal manifest; a failed or incomplete stream cannot publish the store or training plan. The correction preserves indexed identity checks and existing feature semantics.

Local Python 3.11.9 validation: **308 V2 tests passed** (all 300 reviewed tests plus eight focused regression cases); Ruff passed; compilation passed; `pip check` found no broken requirements; API smoke test confirms `/health` 200 and `/ready` 503. Synthetic parity covers all three benchmark datasets, external sorting, equal-bin and future isolation, source identity, explicit exclusions, indexed Cold Start, fold-only preprocessing, training-only resampling/weight recalculation, sealed holdout, disabled configurations and artifact schema. No selected-dataset rows were fitted or used in the synthetic tests.

Controlled synthetic PaySim-shaped measurements on Windows/Python 3.11.9: 400 and 800 reference rows took 0.146413 s and 0.193611 s; 400, 800 and 4,000 externally sorted streamed rows took 0.481074 s, 0.863880 s and 4.938562 s. Python traced peaks were 275,436/528,884 bytes for reference and 109,163/167,830/313,162 bytes for stream. These exclude preconstructed input, SQLite/native memory, scratch disk and model matrices. They do not establish full-dataset or Kaggle performance. See `BENCHMARK_PERFORMANCE_REPORT.md`.

After hardening, a separate controlled synthetic probe measured 400/800/4,000 streamed rows in 0.424197/0.839566/4.788764 seconds. This does not establish full-dataset throughput or resource budgets.

## Remaining gates

No new dataset was downloaded; no PaySim, ULB or IBM model was trained; no large optional ML dependency was installed; no GNN was built or trained. The Kaggle notebooks, model run modes and source-time profiles remain disabled/unapproved. Before 7B.2: implement actual XGBoost and LightGBM fit adapters in an approved optional dependency environment; connect verified source rows, feature store, chronological partitions, fitted preprocessing and model matrices at bounded scale; configure dataset-specific windows and class-support checks; measure/enforce RAM, scratch disk and process-level deadlines; run real-estimator smoke tests on synthetic fixtures; obtain dataset-specific usage approval and IBM source acquisition-lineage evidence; verify Kaggle execution. XGBoost and LightGBM remain the primary tabular models; GNN is scheduled for Increment 8. Commercial, bank-grade and production gates remain closed.

**Decision:** GO for independent technical review of Increment 7B.1. NO-GO for 7B.2 public-dataset training or PR merge without explicit owner approval.
