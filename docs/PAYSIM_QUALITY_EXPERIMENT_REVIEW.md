# PaySim quality experiment checkpoint

## Integration and immutable baseline

PR #16 was independently approved at `9048b4bcfcbbbee0685905b0659645e741db1ec6` and merged into `v2/swiss-banking` as `3967ded85dca79f868b89fe18619d293ccb34dff`. The integration-branch V2 foundation and ML smoke jobs passed on that merge SHA. Local post-merge validation passed 370 V2 tests, Ruff, compilation, foundation and ML dependency checks, synthetic native/pipeline/PaySim smokes, `/health` 200 and `/ready` 503. The ten PaySim baseline models and ten prediction exports retained their verified hashes; the five-fold final holdout remained sealed. ULB's ten models, five preprocessors and 194,415 aligned outer-validation predictions remained intact. `main` and V1 were unchanged.

The approved PaySim baseline used four features and trained five chronological folds for each estimator. It remains a **technical research baseline**, not accepted predictive quality or a banking model.

## Existing prediction analysis, without a new fit

The ignored local evidence file `data/tools/PAYSIM_BASELINE_THRESHOLD_ANALYSIS.json` has SHA-256 `874dd205bcf7d768740f4bc5a3bf61f888ed8773f5a37e5e1a72530d87ee2784`. The analysis reverified each export and source-row digest and counted 5,216,990 outer-validation predictions with 5,745 positives. It did not read the final holdout or train a model.

| Model / retrospective policy | TP | FP | FN | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost, threshold 0.5 | 4,686 | 418,001 | 1,059 | 1.11% | 81.57% | 8.02% |
| LightGBM, threshold 0.5 | 3,498 | 673,224 | 2,247 | 0.52% | 60.89% | 12.92% |
| XGBoost, top 100 alerts / 100k | 1,177 | 4,040 | 4,568 | 22.56% | 20.49% | 0.078% |
| LightGBM, top 100 alerts / 100k | 227 | 4,990 | 5,518 | 4.35% | 3.95% | 0.096% |

No fixed threshold in the tested grid jointly achieved recall ≥80%, precision ≥50%, FPR ≤0.1% and F1 ≥60%. These are indicative research targets, not guaranteed outcomes or universal bank standards. The five-fold mean Average Precision was approximately 0.324 for XGBoost and 0.073 for LightGBM. LightGBM's best tree counts were 1, 2, 2, 2, 2, versus XGBoost's 199, 500, 297, 500, 310. The native baseline stopped on inner-window binary log loss while candidate selection is governed by Average Precision; LightGBM's tiny best-tree counts justify a controlled early-stop metric study. The synthetic AP-metric smoke validates the software path, **not** a PaySim improvement.

The alert rankings above are retrospective on confirmed source labels, not a live queue or prospective alert-budget performance. Pooling folds also masks temporal instability; fold-level metrics and Cold Start cohorts must remain in the final comparison. Thresholds selected from outer validation would be exploratory and must not be described as independent validation. The holdout cannot be opened to select thresholds, features or hyperparameters.

## Local validation of this review revision

The full V2 suite passed **380 tests** (one existing Starlette deprecation warning). Ruff, Python compilation, `pip check` in the foundation and isolated ML environments, and API checks (`/health` 200, `/ready` 503) passed. The existing five-fold synthetic pipeline and PaySim baseline smokes passed with the holdout sealed. Real XGBoost 3.1.3 and LightGBM 4.7.0 synthetic smokes passed with both log-loss and AP-oriented inner stopping and model reload parity. The `paysim-quality-v2` synthetic smoke planned five chronological folds, ingested 360 synthetic rows, fit both native estimators on each of the three families for one fold, checked a fit-only 8-positive/72-negative support and 9.0 class ratio, wrote aligned outer-validation exports and left the synthetic holdout sealed. A 200-row randomized reference parity test covered equal-step exclusion, 24-step windows, exact amount sums and pair activity. None of these scores estimate real PaySim improvement.

## Versioned quality experiment design

`paysim-quality-v2` adds strictly earlier 24-step activity, exact amount sums, origin/destination amount-pattern categories and prior origin→destination pair activity; see `PAYSIM_FEATURE_AVAILABILITY.md`. Its SQLite state has indexed entity-step and pair keys, with memory bounded by a single step's pending entities. Per-row history lookup scans at most 24 step aggregates, so work is linear in source rows with bounded per-row history; actual full-source runtime and total process memory remain unmeasured. The public runner still defaults to `baseline-v1`.

The immutable quality experiment descriptor has SHA-256 `fbe2250cde443472355a84231f3abb4b827235823dc7e2bf4e767b793dbc5a61`. The approval loader requires that exact experiment identity for the new path; a prior baseline approval is rejected. The runner checks five folds, both models, exact source/config identities, a clean reviewed Git revision and complete source-row ingestion before fitting. Each fold trains both estimators on the same selected family, with separate inner stopping and outer validation, then exports private aligned predictions and Cold Start cohorts. Every model manifest records its selected features, preprocessing hash, fit-only ratio, stop metric, best tree, native resources and validation score. The synthetic end-to-end smoke exercised all three families and both native estimators on one fold, verified a five-fold chronological plan, fit class ratio 9.0, native reload parity and a sealed holdout. It did **not** use public PaySim rows or measure public-data quality.

The first reviewed experiment should compare XGBoost and LightGBM on the same five chronological folds and the three locked families: transactional-only, behavioral-only and combined. That is **30 new native fits** (3 families × 2 models × 5 folds), subject to a separate exact approval and resource plan. Use training-only preprocessing, fit-only class weighting, the same inner stopping windows and outer validation windows, and the still-sealed final holdout. A separate controlled LightGBM comparison should examine AP versus log-loss inner stopping and fit-only class weighting, because the baseline stopped at one or two trees. A small, predeclared XGBoost/LightGBM hyperparameter search may follow only if the family comparison provides evidence; cap trials and record every attempted configuration. Avoid using the outer fold both to choose hyperparameters and to claim an unbiased score. Inner tuning and stopping roles must be separated before that search. Do not silently add more fits or alter the approved baseline.

For every future candidate, report Average Precision, precision, recall, F1, TP, FP, TN, FN, FPR, temporal spread across folds, Cold Start cohorts and realistic alert capacities. Include the selected feature names, source hash, feature-set ID, preprocessing columns, fit-label support, class ratio, stop metric, best tree, native parameter values, source-row identities, model hash and reload-parity error. The dataset is synthetic and lacks certified banking coverage, absolute event/availability timestamps, verified ISO currency and confirmed label availability. It cannot establish bank-grade performance.

## Execution gates

This branch is a code and synthetic-fixture review checkpoint. The current PaySim baseline approval authorizes only the already completed ten fits; it does not authorize the 30 quality fits or an optimization campaign. A new external owner approval must bind the reviewed code SHA, verified source hash, manifest, chronological windows, two model configuration IDs, exact feature-experiment ID and maximum total pipeline duration. The previous 14,400-second ceiling remains the baseline default; a higher quality-run limit, up to the coded 28,800-second maximum, requires explicit owner authorization in the new hashed approval file. The existing aggregate controller, source integrity, complete ingestion, resource supervision, duplicate-run prevention and holdout controls remain mandatory. Full-source resource preflight is needed for the larger quality store. Independent GO/NO-GO review and required GitHub Actions on the exact final SHA precede any public-data fit. Commercial, bank-grade and production gates remain closed. IBM AML follows PaySim quality work and retains its own pending license and acquisition-lineage gates.

## Targeted execution hardening for independent review

The quality runner now claims a durable, single-use approval receipt immediately before its first native fit. A failed pre-fit source or resource check does not consume the record. An interrupted campaign retains its receipt, incomplete marker, model files and a per-pair checkpoint. Each completed pair records the preprocessing, native model, native result and row-aligned prediction-export hashes. A subsequent run needs a **new** owner-approved external record binding the exact old checkpoint SHA-256 and original approval SHA-256. The recovery loader checks the original consumed receipt, exact code/source/plan identities, contiguous pair order and every artifact digest before copying finished pairs. The synthetic native smoke demonstrated reuse of two verified model/fold pairs without another fit. If all 30 pairs were fitted but final publication failed, the recovery authorization is consumed before no-fit publication. The source lock still prevents concurrent campaigns.

The quality controller enforces the approved aggregate RSS, available-RAM and scratch limits, a maximum 30-second supervision sampling gap, and execution-scoped Windows keep-awake behavior. The quality campaign can accept an externally approved deadline up to 28,800 seconds; the existing baseline keeps its 14,400-second policy. All dataset, temporal, model, worker, fit and holdout guards remain active. The full-source no-fit diagnostic writes aggregate-only feature and resource measurements under ignored `data/experiments/`; raw rows, row-level predictions and trained models do not enter Git or the review ZIP.

The current revision is **not an execution approval**. A reviewed final code SHA and three successful required CI jobs, measured resource capacity, independent technical GO, a new external `ExecutionApproval` with actual owner authorization and independently verified SHA-256 remain mandatory before any of the 30 public-data fits. The currently defined feature families and hyperparameters are frozen for that comparison. Any further behavioral features, LightGBM stopping controls or bounded hyperparameter search require separately versioned, reviewed configurations and execution scope. Outer-validation results used to choose candidates are development evidence; the final holdout stays sealed.

The first full-source no-fit diagnostic exceeded its 7,200-second preflight deadline during history construction. A tooling restart interrupted the parent resource supervisor while its child continued, leaving a gap in the aggregate trace. This attempt is therefore **not** complete resource acceptance, regardless of whether its aggregate feature summary later finishes. The preflight script now allows up to 14,400 seconds for a fresh supervised diagnostic only; this does not change the 900-second native-fit limit or authorize a 30-fit campaign deadline. A complete supervised resource measurement and independent acceptance remain prerequisites to the external execution approval.

## Completed supervised preflight and verified reuse work

The fresh supervised run `paysim_quality_preflight_20261228T102545Z` completed
all 6,362,620 rows with zero exclusions, five chronological folds and the
final holdout sealed. Its 11,791.563-second duration, 537,509,888-byte peak
process RSS, 6,510,915,469-byte peak scratch and 10,842 supervision samples
were within the preflight limits. The 11-feature diagnostics, Cold Start
cohorts, reference matrices and limitations are documented in
`PAYSIM_FEATURE_STORE_REUSE.md` with artifact hashes and fold class support.
The completed SQLite store is retained privately, outside Git.

PR #17 now adds a reviewable read-only store reuse path and an optional
evidence digest in the external execution approval. The original completed
store and its reports are not modified. Training remains blocked until the
reuse evidence, final code revision, required CI, independent review and a
new owner-approved 30-fit execution record have all been verified. No quality
fit or holdout scoring has occurred.

At this hardening checkpoint, the complete V2 suite passed **386 tests**; Ruff, compilation and `pip check` passed in both existing environments. Native XGBoost and LightGBM synthetic smokes, the five-fold synthetic pipeline, the PaySim baseline smoke and the three-family quality smoke passed. The quality smoke confirmed two verified pair artifacts were reused without new fits. `/health` returned 200 and `/ready` returned 503. These are local results for the uncommitted worktree at the time of measurement; CI status for the final pushed SHA must be recorded separately. No public quality model was fitted.

At the subsequent Feature Store reuse checkpoint, the full V2 suite passed
**398 tests** (the 386-test baseline preserved), Ruff and Python 3.11
compilation passed, and `pip check` passed in the foundation and isolated ML
environments. Synthetic native, pipeline, baseline and quality smokes passed;
the API again returned `/health` 200 and `/ready` 503. The finalized 3.74-GB
store passed full SQLite, row-fingerprint and read-only verification without
changing its hash. The local review does not replace the final PR SHA checks,
independent GO/NO-GO decision or external training approval.
