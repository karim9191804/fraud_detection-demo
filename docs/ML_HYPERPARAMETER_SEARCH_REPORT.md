# Bounded model search status

No public-source hyperparameter search was run. Existing `BoostingRunConfig` and `bounded_search_candidates` enforce finite candidate allowlists, at most 50 trials, bounded workers and a declared primary metric of Average Precision. The approved execution path currently uses one conservative configured candidate per model and fold; that is a one-trial baseline, not an optimized model. Any later multi-trial plan must be included in the dataset-specific external approval record before fitting.

Training-only negative/positive class ratio supplies `scale_pos_weight` when configured. The synthetic pipeline does not undersample, preventing double compensation. A future undersampling experiment must record the selected training distribution and recompute its weight from those selected rows. Early stopping uses an inner chronological tail of the training period, never the outer validation or final holdout. Model comparison uses the same outer metric implementation; internal XGBoost `aucpr` and trapezoidal PR-AUC are not substituted for Average Precision.

Search seed, trial count, parameters, selected iteration, fold identity, elapsed time and process-tree RSS belong in each private run artifact. No selected hyperparameters or public metrics exist yet.
