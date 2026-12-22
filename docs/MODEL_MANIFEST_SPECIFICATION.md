# Candidate model manifest v1

`CandidateModelManifest` requires model ID/version, dataset ID and exact file SHA-256, matching dataset-specific FeatureSet ID/version, ordered predictor names/types, preprocessing and evaluation IDs, source URL and mapping identity, hyperparameters/seed, source-bin train/holdout boundaries, threshold/calibration policies and runtime environment. The identity is a canonical JSON SHA-256. Approval is fixed to `PENDING_REVIEW`; usage is fixed to `RESEARCH_ONLY_NO_PRODUCTION`.

A candidate manifest is metadata, not a fitted model or production authorization. In particular it does not claim trusted UTC timestamps, available labels, bank-certified history or approved commercial rights. Later model artifacts must carry their own hashes and independent governance approval. Never place fitted preprocessing or weights in the Increment 7A repository.

`ordered_features` in this candidate manifest names the **source FeatureSet predictors**. A later fitted model artifact must additionally store `FittedPreprocessor.artifact_metadata()["transformed_feature_names"]` in its exact vector order, together with the fitted preprocessing identity. Feature importance and SHAP positions must be mapped only through that ordered transformed schema; the current Increment 7A model interface does not generate explanations or trained artifacts.

For 7B.1, a diagnostic temporal split alone does not authorize a training plan. `plan_experiment` requires a completed `IngestReceipt` from the validated feature store and checks its accepted-row and exclusion fingerprints against the split manifest. No model artifact or production status is created by that receipt.
