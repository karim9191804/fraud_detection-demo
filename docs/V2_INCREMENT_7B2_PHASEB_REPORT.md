# Increment 7B.2 Phase B — execution checkpoint

This document is the historical pre-execution checkpoint from 2026-12-22. The authorized private ULB run was subsequently completed; current results, artifact identities and validation limitations are recorded in [ML_TRAINING_RESULTS.md](ML_TRAINING_RESULTS.md) and [MODEL_ARTIFACT_INVENTORY.md](MODEL_ARTIFACT_INVENTORY.md). Statements below about fitting being blocked describe the earlier checkpoint only.

## Runtime correction after the private preflight

The conflicting legacy `requirements-benchmark.optional.txt` now delegates to the authoritative `requirements-ml-experiment.txt` used by Python 3.11 local validation and CI; no model package was upgraded. An offline `pip --dry-run --no-index` check resolved all listed versions from the existing environment. The source compatibility message and execution guide now point to that same specification. The foundation Python support range is unchanged.

The local Docker daemon has an existing Linux image with Python 3.11.16, but it contains XGBoost 3.2.0 rather than the reviewed 3.1.3. It is a V1 image and was inspected read-only with network disabled; it is **not** a validated V2 training image. The current Kaggle image still exposes Python 3.13.18 and no Python 3.11 interpreter. No Python or ML dependency was downloaded, installed or changed in either remote runtime. A compatible isolated Linux image or private wheelhouse remains necessary before remote training.

The existing `execute_approved_research` runner checks `git rev-parse HEAD` and a clean tracked tree. A plain source ZIP cannot satisfy this identity check. The local bundle builder therefore creates a shallow, filtered Git checkout limited to the ULB code and configuration while preserving the exact commit identity. Its exclusion check fails if a tracked V1 model blob is still available locally. The bundle has **not** been uploaded; approval is required before transferring project code to Kaggle. Public-source fitting remains blocked by the separate dataset-specific legal/owner approval gate.

Date: 2026-12-22. Branch: `feature/v2-kaggle-training-execution`, based on integrated Phase A commit `1c49e8ad97ca6595681d65e48c265bc36148c8ae`. This is a **pre-execution checkpoint**, not a claim of completed Kaggle training. The final branch SHA, PR and exact CI conclusions belong in the external post-CI handoff to avoid a recursive commit mismatch.

## Status by dataset

| Dataset | Preparation | Approval | Kaggle run | XGBoost / LightGBM | Holdout |
| --- | --- | --- | --- | --- | --- |
| ULB card fraud | Authenticated v3 reacquisition on 2026-12-23 matched the existing 284,807-row source SHA-256; five candidate source-time folds have both classes. | Owner scope and internal research license review recorded. **Fitting BLOCKED:** exact-SHA independent review, external approval record and adequate local RAM headroom remain outstanding. The selected first run is private local Python 3.11.9. | NOT STARTED | NOT FITTED / NOT FITTED | SEALED |
| PaySim | Existing 6,362,620-row file reverified read-only. Separate large-scale resource plan still required. | **BLOCKED:** separate rights and execution approval. | NOT STARTED | NOT FITTED / NOT FITTED | SEALED |
| IBM HI-Small | Existing 5,078,345-row file reverified read-only. Source-day candidate folds retain atypical late-period support. | **BLOCKED:** acquisition lineage, rights and separate execution approval. | NOT STARTED | NOT FITTED / NOT FITTED | SEALED |

The local source preflight matched the existing `INCREMENT7B2_SOURCE_PREFLIGHT.json` byte-for-byte; the aggregate-only temporal preflight matched `INCREMENT7B2_WINDOW_PREFLIGHT.json`. The original checkpoint had no new dataset download. Subsequently, an authorized Kaggle v3 archive was downloaded to ignored local storage solely for source verification; its CSV matched the existing source hash. No source was uploaded, ingested into a Phase B feature store or used for model fitting. One **private no-data Kaggle runtime preflight** completed; there are no public model scores, Cold Start results, training-resource observations, prediction files or candidate artifacts. The earlier XGBoost/LightGBM synthetic scores prove only local functionality.

## ULB decision package

`DATASET_EXECUTION_APPROVAL_STATUS.md` records the exact ULB source hash, 284,807-row count, pending manifest ID, candidate temporal config ID, two model config IDs, five fold supports, sealed final holdout and proposed CPU limits. The plan is one baseline candidate for XGBoost and one for LightGBM, with training-only preprocessing and class weighting, separate inner chronological early stopping and outer validation. It is not an optimized search. ULB has no account/customer IDs; account-level Cold Start cannot be reported.

The tracked ULB manifest now records the owner's scoped internal research license decision as `license_review=APPROVED`; this change creates a new manifest identity and code SHA requiring CI and independent review. The candidate window profile deliberately remains `CANDIDATE_UNAPPROVED` and `execution_approved=false`; an external `ExecutionApproval` must bind its identity and the exact final reviewed revision, source SHA/row count, model IDs, CPU/RAM/disk/time limits and private local output location. References: [internal license decision](ULB_INTERNAL_RESEARCH_LICENSE_REVIEW.md) and [authenticated v3 acquisition](ULB_V3_ACQUISITION_VERIFICATION.md). A notebook mode flag or manifest field alone cannot open the gate.

## Optional Kaggle preflight and selected local execution

The owner confirmed authentication for account `jamelbettaieb` with Kaggle CLI 2.2.6 at `C:\Users\MSI\.venv-kaggle\Scripts\kaggle.exe`. This task then independently listed the account's notebooks and ran version 2 of a new [private, no-data CPU preflight](https://www.kaggle.com/code/jamelbettaieb/fraudguard-v2-private-runtime-preflight), which completed. CLI-pulled metadata confirmed privacy and no dataset attachments. `KAGGLE_RUNTIME_PREFLIGHT_REPORT.md` records the actual image, Python, package, CPU, RAM, disk and network observations.

The running Kaggle image supplied Python 3.13.18 with no `python3.11` executable, conflicting with this project's declared `>=3.11,<3.12` requirement. XGBoost 3.4.1 and scikit-learn 1.6.1 also differ from the optional pinned experiment set. GitHub TCP connectivity was unavailable despite metadata Internet being enabled. The Kaggle session-time limit, private artifact retention and usable scratch quota remain unverified. These block a future Kaggle run, but do not block the selected private local Python 3.11.9 path. Local execution still requires the genuine dataset-specific decisions, exact acquisition provenance, independently reviewed approval state and sufficient free RAM.

## Validation and disposition

No Phase A implementation, model family, dataset mapping, split definition or CI training policy was changed. Local checks on this documentation-and-preflight-notebook branch passed: **330 V2 tests** (one existing Starlette deprecation warning plus two pytest-cache permission warnings), Ruff, Python compilation, foundation and isolated-ML `pip check`, real local XGBoost 3.1.3 and LightGBM 4.7.0 synthetic native smoke, and the five-fold synthetic pipeline. The focused API test confirmed `/health` 200 and `/ready` 503. The synthetic pipeline reported 20 positive / 180 negative fit labels, `scale_pos_weight=9.0` for both native models, completed ingestion receipt, and a sealed final holdout. These are not public training metrics. GitHub Actions must remain synthetic only. Main and the original V1 repository remain outside the change scope.

**GO** for independent review of the updated authorization package. **NO-GO** for public-dataset fitting or Increment 7C until local resource headroom, independent final-SHA review and the external execution approval are resolved. PR merge remains owner-gated. Commercial, bank-grade and production gates remain closed. GNN is reserved for Increment 8. This historical checkpoint reported 330 tests; current validation belongs in the exact-SHA external handoff.
