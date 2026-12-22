# Kaggle execution runbook — preparation only

**Current gate:** Increment 7B.1 is executable only on local synthetic fixtures. The three notebooks retain `RUN_TRAINING = False`, placeholder immutable revision/input paths, disabled model configurations and unapproved temporal source windows. Do not upload notebooks, install large optional ML packages, download data or fit public datasets without separate owner authorization for 7B.2 and dataset-specific rights review.

For a future approved experiment, follow this sequence separately for PaySim, ULB and IBM HI-Small:

1. Pin an independently reviewed immutable Git commit; record Python, platform, optional package versions, CPU/GPU type and resource quota. Use a private Kaggle environment with no bank data or credentials in notebooks.
2. Obtain dataset-version-specific usage approval. Verify manifest ID, exact file SHA-256, source schema and acquisition lineage. IBM local lineage remains unresolved. Record invalid rows with reasons; never silently treat unknown labels as negatives.
3. Choose an approved versioned dataset-specific source-time profile after measuring class support. Freeze five chronological folds where feasible, gaps and a final independent holdout. Report inability to form five folds. Never random split or invent UTC/label availability.
4. Stream validated source rows through the shared external-sort and incremental feature engine. Keep temporary JSONL/SQLite files under private ignored scratch storage; monitor disk and one-bin entity cardinality. Spool feature rows by exact source-row identity.
5. Build each fold's Cold Start index from training-visible rows. Fit the disk-backed preprocessor and any resampling on training rows only; transform validation without fitting. Preserve the exact transformed column order in the artifact manifest.
6. Run only the owner-approved XGBoost/LightGBM configuration with a supervised process-level wall-clock limit, bounded workers and trials. Use chronological validation for early stopping and Average Precision selection. GPU availability/compatibility must be verified; the 7B.1 repository does not install or test optional libraries.
7. Calibrate and choose thresholds on validation only. Report PR-AUC/AP, ROC-AUC, precision, recall, F1, MCC, FPR, fixed-FPR recall, alert-budget metrics, Brier score, cohort performance and fold stability with undefined states explicit. Keep the final holdout sealed until one-time independent evaluation after selection.
8. Export only reviewed metadata/artifacts with dataset, split, FeatureSet, fitted preprocessing, dependency and source fingerprints. Do not export raw rows, secrets or confidential bank records. A fitted benchmark model remains research-only and never activates production scoring.

The current `BoostingRunConfig` records worker/trial/time budgets and library parameter mappings; the disabled synthetic-only runner does **not** enforce a killable wall-clock deadline for native libraries. A process supervisor, bounded fold data loader, actual optional-library adapter, Kaggle runtime verification and artifact review must be completed and tested before 7B.2 fitting.
