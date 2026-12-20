# V2 roadmap status

| Increment | Scope | Status |
| --- | --- | --- |
| 1 | Modular foundation and CI | Merged |
| 2 | Canonical Swiss banking transaction contract | Merged |
| 3 | Point-in-time reference feature engineering | Merged |
| 4 | Temporal validation and Cold Start evaluation framework | Merged |
| 4B | Banking contract and temporal data hardening | Submitted for independent review; unmerged |
| 5 and later | Dataset selection, source certification, model experiments, GNN and production capabilities | Not authorized or started |

Before real training, obtain an approved dataset and establish target provenance, bank-certified status and label observations, as-known-at coverage, runtime IANA timezone database provenance, an approved bidirectional FeatureSet and a frozen evaluation snapshot. Increment 4B supplies reference interfaces and synthetic tests; it does not assert that these bank-specific source gates have been met.
# Increment 5 candidate specification

Increment 5 introduces a synthetic schema-2 mapping profile, seven bank-neutral posting features and specifications for deferred AML, graph, customer context and dataset assessment. It does not approve a production model manifest or select a Kaggle dataset. The integration branch remains the review target; Increment 6 requires separate owner approval.
