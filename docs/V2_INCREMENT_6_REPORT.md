# Increment 6 acceptance report — dataset selection and compatibility

Date: 2026-12-20. Branch: `feature/v2-kaggle-dataset-selection`. Base: `v2/swiss-banking` at `33e2f76da02c55f36ee4660635a606bae71c0de5`. This report describes the candidate revision; final SHA, PR and CI results belong in the external review handoff so a report edit cannot create a recursive commit mismatch.

## Delivered

- Seven-dataset inventory with Kaggle links, publisher lineage and version/license metadata. PaySim v2, ULB v3 and IBM HI-Small have measured aggregate profiles; other raw-file measurements remain unknown.
- Reproducible weighted comparison and 357-row feature compatibility matrix: seven datasets × (24 reference plus 27 schema-2 candidate definitions). The latter includes all seven implemented, six proposed and fourteen blocked schema-2 features.
- Four conservative, versioned restricted mapping specifications and manifests. PaySim, ULB and IBM have measured file hashes. None claims bank-grade schema-2 mapping.
- Executable PaySim restricted-row parser with exact Decimal validation, relative-time preservation, dataset/file/row scoping and duplicate/ordering rejection. No account postings, calendar time or currency are fabricated.
- Minimal schema-2 synthetic evaluation integration: source binding and FeatureSet execution compatibility, transaction/decision/label availability, five chronological folds, holdout isolation and account-based Cold Start with explicit missing customer context. Existing schema-1 behavior remains valid.
- Dataset-specific temporal, AML, graph, Cold Start, Swiss banking gap, licensing and Kaggle preparation analyses. No model or GNN training.

## Final evaluation hardening for PR #11

- Temporal bins now retain source positives, source negatives, invalid labels, invalid amounts and eligible class counts separately. Invalid timestamps are excluded before binning. The diagnostic records exclusion reasons and rejects legacy two-number bins, preventing invalid labels from creating apparent negative support.
- Schema-2 Cold Start cohorts distinguish partial, missing, conflicting, uncertified, certified complete and certified empty historical coverage. Certified claims require usable feature counts and no additional unavailability reason. Schema-1 default cohort definitions and manifest behavior remain unchanged; schema-2 cohort definitions are version 2.
- `KAGGLE_TRAINING_PREPARATION.md` separates restricted retrospective benchmark execution, synthetic schema-2 evaluation, bank-grade point-in-time training and commercial model-use approval. The portfolio, pending license reviews and IBM local-file acquisition limitation are preserved.

## Evidence boundary

Kaggle public metadata and original publisher documentation were researched. PaySim and ULB were downloaded from Kaggle; IBM HI-Small was profiled from a pre-existing local file whose size matches Kaggle's version-8 listing. All three profiles include exact headers, counts, nulls, identical-row counts, measured class/time distributions and hashes. PaySim and ULB have 6,362,620 and 284,807 measured rows; IBM has 5,078,345. IBM's raw file is not chronologically ordered. These measurements do not establish source completeness, label availability, bank-grade mapping or Swiss representativeness. The portfolio is conditional research selection.

## Validation and disposition

Local Python 3.11 validation after hardening: 276 V2 tests passed (267 reviewed baseline plus nine focused new cases); Ruff passed; `compileall -q src/fraudguard` passed; `pip check` reported no broken requirements; the targeted API test passed and asserts `/health` 200 and `/ready` 503. The final test run disabled pytest's local cache and emitted only a Starlette deprecation warning. All three approved local files were reprofiled; their SHA-256 fingerprints, row counts and source label statistics match the reviewed revision. The exact final commit SHA, PR and GitHub check run SHAs are recorded in the external review handoff after CI completes. The owner review gate remains required before merging. Increment 7 is not started. No raw datasets, fitted objects, model binaries or credentials are committed.

**Recommendation:** GO for independent review of the measured-profile research and synthetic integration; NO-GO for public-data training or Swiss bank deployment until licensing, mapping, labels-as-of, coverage and temporal support are verified.
