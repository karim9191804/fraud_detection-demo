# Increment 7A readiness gates

| Gate | Current decision | Evidence required to advance |
| --- | --- | --- |
| Restricted retrospective benchmark preparation | Framework implemented on synthetic fixtures; real-data execution **disabled** | Reconfirm exact file hash and license, source schema, invalid-row manifest, dataset-specific chronological windows and class support, sealed holdout, and the bounded-memory indexed feature engine specified in `BENCHMARK_SCALABILITY_PLAN.md`; independent approval for Increment 7B. |
| Synthetic schema-2 evaluation | Executable from Increment 6 | Only synthetic bank postings and explicit source binding; no public dataset is bank-certified. |
| Bank-grade point-in-time training | **Blocked** | Trusted transaction/status availability, confirmed label availability, certified coverage as known at decision cutoff, bank-approved mapping and training/serving parity. |
| Commercial model usage | **Blocked** | Owner and legal review of exact dataset terms, attribution, redistribution, derived-data and model-artifact obligations. All selected manifests retain `PENDING` license review. |
| Production activation | **Blocked** | Separate model governance, calibration, validation, security and operational approval. A successful fit never changes this gate. |

Restricted benchmark results cannot be promoted into a banking model manifest. No dataset training, fitted preprocessing, model weights or production scoring occurs in Increment 7A.
