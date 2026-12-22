# Future graph compatibility handoff — no GNN in 7B.1

The default tabular model preparation now targets XGBoost and LightGBM. GNN design and training belong to Increment 8. Logistic Regression remains an optional lightweight baseline; Random Forest and CatBoost interfaces remain for compatibility but are outside the default training workflow.

| Source | Source-supported graph ingredients | Restrictions before Increment 8 |
| --- | --- | --- |
| PaySim v2 | Synthetic origin and destination IDs, transfer type, amount and relative step | Verify whether each transaction type is an economic edge; preserve exact source step and same-step isolation. IDs do not prove bank customers. |
| IBM HI-Small v8 | Bank-scoped sender/receiver IDs, synthetic transfer, amounts/currencies, source minute | Directed transfer graph may be derived, but transfer is not two independently observed posting legs. Source timezone, event availability and bank history are unverified. |
| Elliptic v1 | Published transaction-graph dataset metadata only | No local Elliptic file was acquired in 7B.1. Review exact graph files, node/edge semantics, temporal labels and dataset rights before any transform or fit. |
| ULB v3 | Anonymous PCA row features and amount | No customer/account or graph identity may be fabricated. Tabular-only benchmark. |

Any future graph snapshot must enforce strictly earlier source-time visibility, equal-bin isolation, dataset/file provenance and label-independent construction. Public graph benchmarks do not establish a Swiss bank graph contract. No GNN, graph training or graph performance result is delivered here.
