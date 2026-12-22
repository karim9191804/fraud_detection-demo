# Increment 7B.1 readiness gates

| Gate | Current decision | Evidence required to advance |
| --- | --- | --- |
| Restricted retrospective benchmark preparation | Indexed feature, Cold Start and preprocessing paths implemented on synthetic fixtures; real-data fitting **disabled** | Reconfirm exact file hash and license, source schema, invalid-row manifest, dataset-specific chronological windows and class support, sealed holdout, full-scale resource measurements, optional boosting adapters and process supervision; independent approval for Increment 7B.2. |
| Synthetic schema-2 evaluation | Executable from Increment 6 | Only synthetic bank postings and explicit source binding; no public dataset is bank-certified. |
| Bank-grade point-in-time training | **Blocked** | Trusted transaction/status availability, confirmed label availability, certified coverage as known at decision cutoff, bank-approved mapping and training/serving parity. |
| Commercial model usage | **Blocked** | Owner and legal review of exact dataset terms, attribution, redistribution, derived-data and model-artifact obligations. All selected manifests retain `PENDING` license review. |
| Production activation | **Blocked** | Separate model governance, calibration, validation, security and operational approval. A successful fit never changes this gate. |

Restricted benchmark results cannot be promoted into a banking model manifest. No selected-dataset training, fitted preprocessing artifact, model weights or production scoring occurs in Increment 7B.1. Synthetic fold-preprocessing tests do not open any usage gate.

The 7B.1 validated training-plan path requires a completed `IngestReceipt` bound to the temporal manifest's source identity, accepted-row fingerprint and excluded-row reasons. Its expected physical row count and file SHA-256 must come from an independently verified complete-file profile; an operator-provided count alone cannot certify completeness. A failed or interrupted stream deletes its unpublished feature store. This gate does not replace dataset-specific legal approval or the 7B.2 execution prerequisites.

In 7B.2 Phase A, the real CPU libraries and synthetic source-to-model path passed locally. Three source-file hashes, schemas and physical row counts were rechecked, and five-fold candidate class support was recomputed from aggregate profiles. Public execution remains **blocked** because dataset-specific owner/legal approvals, IBM lineage where applicable, Kaggle runtime verification and full-scale resource certification are absent. The runner rejects pending licenses and unmatched external approval records before public source ingestion. No successful synthetic fit opens the restricted public, commercial, bank-grade or production gates.
