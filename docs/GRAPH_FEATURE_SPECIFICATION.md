# Candidate temporal graph feature specification

Proposed node type: tenant-scoped account token. Proposed edge type: directed posted transfer represented by an economic-transfer ID where linked, or a conservatively eligible external posting ID. An edge has event time and derived availability time. `project_transfer_edges_as_of` already withholds incomplete linked internal pairs and requires posted status. No graph feature or GNN is computed by Increment 5.

| Candidate | Concept | Required data | Historical constraint |
| --- | --- | --- | --- |
| Incoming degree | Distinct source account nodes | Complete eligible incoming edges and nodes | Snapshot cutoff before feature decision |
| Outgoing degree | Distinct destination nodes | Complete eligible outgoing edges and nodes | Snapshot cutoff before feature decision |
| Unique counterparties | Distinct eligible counterparties | Stable tokens and missingness provenance | No future counterparty identity backfill |
| Temporal edge activity | Recent eligible economic transfers | Deduplicated edges and complete coverage | Event window plus edge availability cutoff |
| Weighted account relationships | Same-currency signed flow by account pair | Exact amounts, currency, approved linkage | No cross-currency sum without as-of FX policy |
| Neighborhood behavior | Prior available neighbors and activity | Complete temporal graph | No validation or holdout edges in training |
| Connected components | Reachability in historical snapshot | Complete node and edge population | Recompute only from as-of snapshot |
| Community structure | Cluster pattern in historical graph | Approved algorithm and complete snapshots | Fit only on training snapshots |
| Temporal embeddings | Learned node representation | Training-only graph sequence | Strict temporal folds and independent holdout |
| Inductive and Graph Cold Start | New-node eligibility | Node observation times and graph coverage | New node must be absent from training snapshot |

Cross-tenant edges are forbidden. External counterparties may lack stable account tokens; they must not be silently modeled as in-bank nodes. `GraphSnapshot` enforces node and edge availability, but bank-wide network completeness and customer ownership remain unverified.
