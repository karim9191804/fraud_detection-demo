# FraudGuard V2 roadmap status

| Increment | Scope | Status |
| --- | --- | --- |
| 1 | Modular foundation and CI | Merged into `v2/swiss-banking` |
| 2 | Canonical transaction contract | Merged |
| 3 | Point-in-time reference features | Merged |
| 4 | Temporal validation and Cold Start | Merged |
| 4B | Banking posting and temporal data hardening | Merged |
| 5 | Swiss banking candidate feature mapping | Merged |
| 6 | Public Kaggle dataset selection, restricted mappings and synthetic schema-2 evaluation | Merged into `v2/swiss-banking` |
| 7A | Restricted benchmark and model training readiness framework | Merged into `v2/swiss-banking` |
| 7B.1 | Scalable benchmark preparation and disabled Kaggle workflow | Feature branch; independent review pending |
| 7B.2 | Approved Kaggle dataset training experiments | Not authorized or started |

Increment 7A prepares restricted benchmark execution but does not certify any public dataset as bank-grade training data. Before real training, obtain approved dataset rights and file fingerprints, verify row grain and target meaning, confirm event and trusted availability timelines, establish labels-as-of and certified history, assess per-fold class support, and approve FeatureSet/source binding with a frozen evaluation snapshot. Swiss bank production use requires separate representativeness and source certification. No selected-dataset model or GNN is trained here.

Increment 7B.1 adds externally sorted, indexed source-time feature preparation and fold-specific Cold Start/preprocessing paths. It does not open dataset-use, commercial, bank-grade or production gates. Full source profiling, Kaggle resource verification and actual boosting adapters remain for a separately approved 7B.2; GNN remains Increment 8.
