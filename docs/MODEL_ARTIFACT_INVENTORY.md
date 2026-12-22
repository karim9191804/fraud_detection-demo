# Increment 7B.2 candidate artifact inventory

No public-source XGBoost or LightGBM candidate artifact exists. No trained weights, fitted preprocessing, validation predictions or raw data were added to Git or the review archive. Local synthetic smoke artifacts were created only in ignored temporary directories and cleaned after validation.

For a future approved private run, `approved_pipeline.py` writes a completed ingestion receipt and exclusion-reason counts, source and split identities, per-fold preprocessing schema, native model files, outer-validation predictions and metrics, Cold Start metrics, selected iteration, hyperparameters, resource observations and SHA-256 fingerprints under a private ignored output directory. An `INCOMPLETE_RUN` marker prevents promotion after failure. The final holdout is not materialized or scored. Candidate artifacts remain research-only pending independent validation; an approved private storage and retention policy is still required before export.
