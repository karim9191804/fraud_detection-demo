# Kaggle experimentation preparation, without training

`configs/datasets/*.v1.json` pin conservative mapping specifications. `configs/datasets/manifests/*.json` pin Kaggle identity/version, publisher, license metadata, target, evaluation policy and mapping-file SHA-256. Measured PaySim, ULB and IBM files have `FILES_VERIFIED` plus SHA-256. `scripts/profile_increment6_data.py` streams approved files into aggregate profiles with disk-backed duplicate detection. `scripts/analyze_increment6_temporal.py` reports diagnostic chronological class support. `scripts/build_increment6_artifacts.py` reproduces comparison/compatibility matrices and manifests without network access. `DatasetManifest` validates metadata and measured-file claims.

Future notebook outline, **not executed**:

1. Read the versioned manifest and recheck the Kaggle page/license for the exact version. Obtain any required access/rights approval. Download a single approved file into Kaggle input storage, never into Git.
2. Hash actual bytes; compare with a reviewed manifest update. Inspect full CSV header, row grain and bounded representative samples. Measure nulls, duplicates, field types, class counts, time range and per-window label support. Keep observations and publisher claims separate.
3. Apply only the dataset-specific restricted parser. Separate labels from features. Preserve relative time where absolute time is absent. Never invent currency, account IDs, availability or customer context.
4. Freeze chronological validation and independent holdout before model experiments. Verify temporal, Cold Start and leakage constraints. If label confirmation times are unavailable, report a restricted retrospective benchmark.
5. For any later approved model work, fit preprocessing only on training folds, export lineage/metrics without raw data, and validate dataset/feature/manifest compatibility. No such work occurs in Increment 6.

Kaggle is for public-data experiments. No confidential bank records, production credentials, fitted objects or models are included in this repository or its CI. CI uses only synthetic fixtures and never downloads large data.

## Distinct readiness gates

| Gate | Current state | Required evidence before use |
| --- | --- | --- |
| Restricted retrospective benchmark execution | **Preparation only** | Implement a dataset-specific reader, deterministic source-row identity, explicit invalid-row exclusion manifest, chronological relative-step/time-bin folds with equal-time grouping, frozen independent holdout, and training-fold-only preprocessing. Never infer absolute time, currency, bank posting legs, certified coverage or label availability. Test the execution protocol on small synthetic fixtures before any approved experiment. |
| Synthetic schema-2 evaluation | **Executable on synthetic postings** | The existing tests exercise source binding, cutoffs, label history, tenant isolation, Cold Start and holdout. This does not approve a public dataset as schema-2 bank data. |
| Bank-grade point-in-time training | **Blocked** | Obtain approved bank posting and source-feed mappings, versioned transaction/status observations, certified historical coverage known at each decision cutoff, label availability history, audited economic-transfer linkage and offline/online parity. |
| Commercial model usage | **Not approved** | Review exact versioned dataset rights, intended commercial use and redistribution/model-output obligations with the owner. License reviews in the manifests remain `PENDING`; IBM HI-Small's original local acquisition lineage is unproven. |

These gates are independent. A measured hash or diagnostic class support does not certify banking provenance or permit training. The selected portfolio stays unchanged.
