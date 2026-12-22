# Bounded model search status

## Phase B checkpoint

No public model has been fitted or tuned. The prepared ULB plan names one fixed XGBoost configuration and one fixed LightGBM configuration, each applied to five temporal folds only after approval. A completed one-trial baseline would still **not** be a hyperparameter search. Additional candidates require a separately bounded, reviewed and approved trial plan; neither the outer-fold labels nor the sealed holdout may be used to choose unapproved trials.

## Phase A class-weight correction

The prior positional fold support was `(positive, negative)`. The approved pipeline had read it as `(negative, positive)`, so a 20-positive/180-negative fit produced `20 / 180 = 0.1111111111`. The named support contract now yields `180 / 20 = 9.0`. Both native parameter builders and actual synthetic XGBoost/LightGBM fits received `scale_pos_weight=9.0`; the train matrix and native worker independently reported 20 positive and 180 negative labels. Balanced fits yield 1.0, positive-majority fits yield the exact negative/positive ratio, and disabled weighting yields 1.0. The other partitions do not influence this value.

These corrected synthetic results replace the earlier balanced smoke as evidence for class weighting. They do not establish public dataset performance. The approved execution path remains a **one-trial baseline**, not a completed multi-trial hyperparameter search.

No public-source hyperparameter search was run. Existing `BoostingRunConfig` and `bounded_search_candidates` enforce finite candidate allowlists, at most 50 trials, bounded workers and a declared primary metric of Average Precision. The approved execution path currently uses one conservative configured candidate per model and fold; that is a one-trial baseline, not an optimized model. Any later multi-trial plan must be included in the dataset-specific external approval record before fitting.

Training-only negative/positive class ratio supplies `scale_pos_weight` when configured. The synthetic pipeline does not undersample, preventing double compensation. A future undersampling experiment must record the selected training distribution and recompute its weight from those selected rows. Early stopping uses an inner chronological tail of the training period, never the outer validation or final holdout. Model comparison uses the same outer metric implementation; internal XGBoost `aucpr` and trapezoidal PR-AUC are not substituted for Average Precision.

Search seed, trial count, parameters, selected iteration, fold identity, elapsed time and process-tree RSS belong in each private run artifact. No selected hyperparameters or public metrics exist yet.
