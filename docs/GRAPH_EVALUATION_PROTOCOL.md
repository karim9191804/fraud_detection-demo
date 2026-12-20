# Temporal graph evaluation protocol (v1)

`GraphSnapshot` is a tenant-scoped, cutoff-boundary contract. Each node feature and edge must be available by the snapshot cutoff; edge event time must also precede it. Duplicate node/edge identities, missing endpoints and cross-tenant observations are rejected. `validate_inductive_nodes` checks that declared evaluation-only nodes did not occur in the earlier training snapshot. This is a guard for future graph experiments, not a graph builder or GNN.

Future snapshots should materialize nodes and edges only from as-known-at observations. Fit node encoders, normalization, neighborhood sampling and graph statistics on the training graph. Keep validation and holdout labels out of message passing and propagation. An inductive evaluation must not embed unseen nodes through full-graph preprocessing or quietly switch to a transductive graph. Report new nodes, new edges, missing context and graph Cold Start separately by tenant and time. Preserve temporal folds for graph and hybrid comparisons.

The current canonical transaction represents outgoing transfers. Incoming transfers, complete counterparty flows, reciprocal circulation and inter-bank edges are unsupported; their absence cannot be interpreted as zero. Real graph construction, GNN training and bank-wide novelty remain deferred.
