# Increment 7B.2 Phase A acceptance and owner checkpoint

Branch: `feature/v2-kaggle-ml-training`, based on integrated 7B.1 commit `03ca7050606173b7dce82eb8985ba4b5cc1cf2cf`. Exact final commit, PR URL and GitHub checks are recorded in the external review handoff after CI to avoid a recursive SHA mismatch.

## Implemented and measured

- Isolated Python 3.11 ML environment with pinned direct optional dependencies; foundation `.venv` unchanged. Real CPU XGBoost and LightGBM workers fit, predict, serialize/reload and verify probability schema on synthetic data. Process-tree deadlines, RSS limits and scratch checks fail closed; GPU use is not silently substituted.
- An external approval record binds the Git revision, dataset manifest, source hash/row count, five-window split, model config identities and resource budgets. Current manifests remain `license_review=PENDING`, so the public runner refuses fitting before it reads a source file. The record's owner/legal references are a trust boundary requiring independent review, not cryptographic evidence of legal clearance.
- The indexed feature store now retains source-bin, coarse bucket, label and source grouping metadata alongside the completed receipt. The disk temporal planner freezes five expanding source-time folds, separate inner early-stop windows and a final sealed holdout. A one-pass fold-local preprocessor and memory-mapped matrices avoid constructing all folds at once. The synthetic end-to-end pipeline passed with 450 ULB-shaped rows and both real estimators.
- Read-only full-file verification reconfirmed all three pre-existing local CSVs' SHA-256, headers, byte sizes and physical row counts. Aggregate-only candidate window preflight found two-class fit, inner stop and validation support for five folds per dataset. Those windows remain unapproved and are not bank-grade as-of partitions.
- Three shared-module Kaggle notebooks were regenerated, default disabled and unexecuted. CI adds an optional-library synthetic smoke job; no public fitting runs in CI.
- The approved runner checks for an unchanged Git working tree and exact agreement among the manifest filename hash, candidate window hash and source bytes. The fit-only `scale_pos_weight` is negative support divided by positive support; a regression covers an imbalanced fold.
- Local validation: 320 V2 tests passed; Ruff, compilation and `pip check` passed in the foundation and isolated ML environments. The API contract tests assert `/health` 200 and `/ready` 503. Both actual native-estimator synthetic smoke scripts passed.

## Blocked execution and limits

No PaySim, ULB or IBM model was fitted. Dataset-specific owner/legal rights decisions remain pending; ULB's latest fetched Kaggle metadata displays `DbCL-1.0` while the prior inventory also mentions ODbL, so the exact obligations require legal clarification. IBM's local acquisition lineage is still unproven. Kaggle runtime and quotas, full-file feature-store/matrix RSS and scratch use, and model-artifact private storage remain unverified. The candidate window plan uses source-relative hours, simulator steps or timezone-unverified calendar days; label availability and bank-certified history are absent. The native runner limits model-worker process trees, while full-source ingestion scale has only synthetic evidence. GPU support is unverified and the public runner rejects GPU configurations.

The final holdout remains unevaluated until Increment 7C. No public model comparison, Cold Start metric, trained artifact or production scoring result is claimed. XGBoost and LightGBM remain primary tabular models; GNN stays in Increment 8. Commercial, bank-grade and production readiness gates remain closed.

**Checkpoint:** GO for independent technical review of Phase A code and synthetic evidence. NO-GO for public-dataset fitting or Increment 7C until exact dataset rights, IBM lineage where applicable, Kaggle/resource checks and explicit dataset-specific owner approval are supplied.
