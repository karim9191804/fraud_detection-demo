# Model selection and evaluation order

1. Freeze source version, file hash, restricted FeatureSet, split configuration and holdout identity. Reject invalid observations with reason codes.
2. Evaluate logistic regression as the first interpretable baseline on chronological training/validation folds. Report all supported metrics and undefined reasons; summarize fold stability and Cold Start cohorts only where source IDs exist.
3. Compare bounded random forest, XGBoost, LightGBM and CatBoost configurations only after baseline review. Tune on temporal validation folds; never inspect final holdout for model selection.
4. Calibrate probability on held-out validation data only. Choose threshold and alert budget with an explicitly frozen policy; report class prevalence and conditional budget scope.
5. Open final holdout once, report uncertainty and the candidate manifest. Independent approval is required before any model artifact is considered for use. Public-benchmark performance cannot authorize bank-grade scoring.

The `BenchmarkModel` default denies fitting; Increment 7A runs no selected-dataset training.
