# Bounded future search plan

`SearchPlan` limits future temporal-validation search to at most 50 trials and four hours, with a deterministic seed and Average Precision objective. It cannot select `use_final_holdout=true`. Default proposal: 20 trials and one hour. Model-specific allowed parameters are enumerated in `benchmark.models`; unrecognized or nonpositive values are rejected. Suggested bounded ranges for later review: logistic `C` 0.01–10; forest 100–500 trees and depth 3–20; boosting 100–500 trees and learning rate 0.01–0.2. These ranges are proposals, not experiments run here.

Keep baseline evaluation, search, probability calibration, threshold choice and final holdout evaluation as separate stages and artifacts. Search uses training/validation folds only. Freeze resource caps, search space and seed before running any experiment. No optimization occurs in Increment 7A.
