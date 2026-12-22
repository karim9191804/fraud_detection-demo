# Increment 7B.1 scalable restricted benchmark engine

`fraudguard.benchmark.scalable.iter_feature_rows` is the streaming path for PaySim v2, ULB v3 and IBM HI-Small v8. The old `build_feature_rows_reference` remains a small-fixture parity oracle; `build_feature_rows` retains its tuple-returning compatibility API and therefore still materializes its output. Full-data preparation must consume the iterator and spool rows to `IndexedFeatureStore` or another reviewed local store.

## Ordering, history and provenance

The source adapter emits `BenchmarkRecord` or `ExcludedRow`. Invalid rows require an explicit `on_excluded` sink; accepted and excluded source-row identities cannot conflict. One execution is scoped to an exact dataset ID and source-file SHA-256. Duplicate source rows and mixed files fail closed.

If source ordering is unverified, records are sorted in bounded JSONL runs by `(source_time_bin, source_row)` and merged with a bounded fan-in. The configuration caps a run at 100,000 records and open runs at 32. The temporary files contain source-derived data and must live in a private, ignored local scratch directory. If ordering is certified, `source_is_ordered=True` still checks monotonic order and rejects a violation.

A disk-backed SQLite index holds source-row identity and entity counts. For each source-time bin, the engine reads only counts committed from earlier bins, emits rows, accumulates that bin's entity deltas, and applies them only at the next bin. Same-bin records cannot influence one another. PaySim uses source origin/destination IDs; IBM uses bank-scoped sender/receiver IDs; ULB has no account identities or historical counters. No bank-grade event time, arrival time, certified history or label availability is fabricated.

For `N` rows, external ordering is `O(N log N)` comparisons/I/O; historical aggregation is `O(N)` indexed operations for a fixed FeatureSet. Python memory is bounded by sort chunk, merge fan-in, one bin's entity deltas and output batch rather than all earlier records. SQLite storage grows with source rows and unique entities. A pathological source-time bin with millions of unique entities can still grow its in-memory deltas; 7B.2 must measure this case and set disk/resource budgets before full fitting.

## Fold preparation

`IndexedFeatureStore` writes ordered feature values under source-row primary keys and reads bounded batches. `fit_for_fold_indexed` scans only `fold.train_rows`, spools numeric values and category vocabulary to temporary SQLite, then fits an exact median, deterministic category order and optional scaling. Validation and holdout remain transform-only. It preserves the `FittedPreprocessor` ordered transformed schema for later artifact metadata and explanations. The in-memory `fit_for_fold` compatibility path now retains row references instead of copying every row into a dictionary, but it is not the full-data execution path.

The temporary store and optional native model matrices still require measured disk, RAM, runtime and cleanup budgets. SQLite native/page-cache allocations are not represented by Python `tracemalloc` results. The 7B.1 tests establish small synthetic parity and invariance; no full selected dataset has been processed by this engine and no performance claim for Kaggle is implied.
