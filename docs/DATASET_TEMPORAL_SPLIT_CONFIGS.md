# Candidate dataset-specific temporal split profiles

Versioned files in `configs/benchmark/splits/` are separate for PaySim, ULB and IBM HI-Small. Each requests five chronological expanding folds, two-class train/validation support, a configurable whole-bin gap and a frozen final holdout. `load_split_profile` rejects missing fields, changed approval status or a reduced fold count. Rolling mode remains supported by the shared splitter but is not the default profile.

| Profile | Source time unit | Status before real execution |
| --- | --- | --- |
| `paysim.v1.json` | Relative integer simulator step | Source-step train, validation, gap and holdout windows **unconfigured**. |
| `ulb.v1.json` | Source-relative decimal seconds | Chronological windows and class support **unconfigured**; no account-level Cold Start. |
| `ibm_hi_small.v1.json` | Source minute string, timezone unverified | Chronological windows and limited final positive support require explicit assessment. |

All profiles have `execution_approved=false` and `source_window_status=UNCONFIGURED`. Numeric bin counts in these files are candidate partition parameters, not measured calendar cutoffs. Before 7B.2, inspect each exact licensed source file's valid/invalid rows and class support by source bin, choose and record dataset-specific cutoffs and gaps, and freeze the final holdout. If five supported folds cannot be formed, report that limitation; do not reduce the count silently, randomly split, move events, or use holdout labels for model selection. These are restricted retrospective benchmarks, not bank-grade as-of evaluation.
