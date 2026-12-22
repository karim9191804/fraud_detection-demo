# Increment 7B.2 public benchmark results

Phase B status on 2026-12-22: **BLOCKED before fitting**. The source-fingerprint and aggregate-window preflights were read-only and unchanged. There are no Kaggle, local-public, or full-data model scores; no fold metric should be inferred from the earlier synthetic smokes.

| Dataset | XGBoost | LightGBM | Reason |
| --- | --- | --- | --- |
| ULB card fraud | NOT RUN | NOT RUN | Dataset-specific owner/legal training approval and Kaggle runtime verification pending. |
| PaySim | NOT RUN | NOT RUN | Dataset-specific owner/legal training approval and full-scale resource verification pending. |
| IBM HI-Small synthetic AML | NOT RUN | NOT RUN | Owner/legal approval, source acquisition-lineage attestation and full-scale resource verification pending. |

No public-dataset model performance comparison, fitted artifact, outer-fold result, holdout result, threshold or calibration result exists. The synthetic scores in `REAL_ESTIMATOR_VALIDATION_REPORT.md` are functional smoke-test evidence only. The final holdout is reserved for Increment 7C and remains unevaluated.
