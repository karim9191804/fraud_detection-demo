# Restricted benchmark scalability gate

## Current implementation and measured source sizes

`build_feature_rows` sorts the complete input, then creates `tuple(prior)` for every target. `extract_features` checks every prior record and, for PaySim and IBM, scans that history again to count entity activity. For `N` accepted rows, sorting costs `O(N log N)`, but repeated copying and scanning cost `O(N²)` time and `O(N²)` cumulative temporary references. Peak resident memory is `O(N)` records/references plus `O(N × F)` feature values, where `F` is the dataset FeatureSet width. ULB has no entity counts but still suffers the per-row history copy and validation scan.

`benchmark_cohorts` separately validates and scans the supplied training history, rebuilds account/counterparty sets, and rebuilds a visible-bin set on each call. Called for each of `N` targets with growing history, it is also `O(N²)` time and `O(N)` temporary memory per call. These implementations are suitable for synthetic correctness tests, **not** complete public-dataset fitting.

| Dataset | Increment 6 measured rows | Current full-history risk |
| --- | ---: | --- |
| PaySim v2 | 6,362,620 | Quadratic origin/destination counting and history copies; millions of records/materialized features exceed a small notebook memory budget. |
| ULB v3 | 284,807 | No account Cold Start, but unnecessary quadratic validation/copies; 29 direct predictors multiply feature storage. |
| IBM HI-Small v8 | 5,078,345 | Quadratic bank-scoped sender/receiver counting and history copies; source-minute grouping and strings increase memory use. |

These row counts are recorded dataset profile measurements, not new data profiling. Time, memory and Kaggle runtime have **not** been measured for a full Increment 7A run.

## Required Increment 7B implementation before full fitting

1. Verify source file SHA-256 and schema, stream records with explicit invalid-row logging, and sort by `(source_time_bin, source_row)` using a bounded external sort or verified chronological input. Do not create fictitious UTC or availability timestamps.
2. Partition the stream into complete equal-time-bin groups. Before updating any state with that group, emit features from strictly earlier bins. Keep deterministic output keyed by source-row identity. Never let same-bin peers see each other.
3. Maintain incremental counts keyed by dataset/file identity and the source-supported entity keys. PaySim uses origin/destination; IBM uses bank-scoped sender/receiver; ULB uses only direct components. Update counters once per completed bin. Use exact source parsing and preserve the current FeatureSet definitions.
4. Build fold-specific Cold Start indexes from **training-visible** entities and bins only. For each target, query a time-aware index of earlier training observations; never derive bank-wide newness. Keep ULB account/customer Cold Start unsupported.
5. Spool bounded feature/partition batches or use an indexed on-disk store. Preserve invalid-row reasons, fold/holdout membership, source identities and deterministic manifests. Keep the final holdout unavailable to model selection and tuning.
6. Add synthetic parity tests against the current implementation for out-of-order input, equal-bin peers, repeated entities, all three dataset contracts and every supported cohort. Add scale tests and measured peak memory/runtime budgets before Kaggle execution. Target `O(N log N)` external ordering and `O(N)` aggregation/index work, with memory bounded by entity state, one bin and a batch rather than all history copies.

The current code remains the reference oracle for small fixtures. A future optimized engine must retain dataset isolation, strictly earlier visibility, source-time semantics, deterministic source-row ordering and existing feature values. No large-scale optimization or selected-dataset training is claimed in Increment 7A.

## Increment 7B.1 implementation status

`build_feature_rows_reference` retains the 7A oracle. `iter_feature_rows` implements bounded-run external ordering, disk-backed source-row/entity indexes and equal-bin delayed updates; `TrainingHistoryIndex` provides fold-specific first-seen lookups. `IndexedFeatureStore` and `fit_for_fold_indexed` spool features and exact-median fitting to disk. Synthetic parity, chronology, exclusion and provenance tests pass. The remaining 7B.2 gates are full-scale resource measurements, dataset-specific source windows/class support, process-level execution limits and dataset-use approval. See `SCALABLE_BENCHMARK_ENGINE.md` and `BENCHMARK_PERFORMANCE_REPORT.md`; no full public dataset execution is claimed.
