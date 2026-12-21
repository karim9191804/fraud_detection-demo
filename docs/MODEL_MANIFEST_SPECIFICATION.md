# Candidate model manifest v1

`CandidateModelManifest` requires model ID/version, dataset ID and exact file SHA-256, matching dataset-specific FeatureSet ID/version, ordered predictor names/types, preprocessing and evaluation IDs, source URL and mapping identity, hyperparameters/seed, source-bin train/holdout boundaries, threshold/calibration policies and runtime environment. The identity is a canonical JSON SHA-256. Approval is fixed to `PENDING_REVIEW`; usage is fixed to `RESEARCH_ONLY_NO_PRODUCTION`.

A candidate manifest is metadata, not a fitted model or production authorization. In particular it does not claim trusted UTC timestamps, available labels, bank-certified history or approved commercial rights. Later model artifacts must carry their own hashes and independent governance approval. Never place fitted preprocessing or weights in the Increment 7A repository.
