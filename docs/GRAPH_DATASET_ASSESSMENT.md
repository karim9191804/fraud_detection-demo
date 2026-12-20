# Temporal graph dataset assessment

| Dataset | Nodes, edges, attributes and labels | Time and evaluation | Decision |
| --- | --- | --- | --- |
| [Elliptic](https://arxiv.org/abs/1908.02591) | Transaction nodes; 234,355 directed payment-flow edges and 166 node features reported in the paper; licit/illicit/unknown node classes. The original graph is **transaction-to-transaction**, not bank account-to-account. | 49 relative steps. Edge availability, any neighbor-derived feature horizon and label observation time must be audited before inductive claims. | Primary graph methodology candidate, not Swiss banking graph substitute; CC BY-NC-ND review gate. |
| [IBM AML HI-Small](https://github.com/IBM-Labs/AML-Data) | Synthetic bank+account nodes and economic transfer rows; amounts/currencies and laundering pattern flags. Sender/receiver can support directed economic edges but not independently observed ledger legs. | Minute event timestamp; no trusted availability or certified graph coverage. Cross-bank identities must stay scoped. | Secondary account-flow graph candidate after file/schema/license verification. |
| [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | Synthetic origin/destination IDs and transfers; no verified posting legs, economic event IDs or per-row currency. | Hour steps only, no bank-grade as-of edge provenance. | Ablation benchmark only. |
| ULB, BAF, IEEE-CIS | No verified bank-account transfer graph. | No valid historical graph snapshot. | Unavailable for reference GNN task. |

No full-dataset embedding or GNN was trained. Transductive access to validation/holdout edges or neighbor aggregates would leak future structure. A future graph pipeline must fingerprint node/edge definitions, reject unobserved or post-cutoff edges, avoid duplicate transfer representations and separate source identities by tenant.
