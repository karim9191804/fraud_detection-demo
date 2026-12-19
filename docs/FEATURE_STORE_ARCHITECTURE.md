# Reference feature store architecture

`MemoryHistoricalStore` is a deterministic, in-memory test reference. Its key is `(bank_namespace, transaction_id)`. It stores one validated canonical transaction per key, ignores an identical replay, and raises on a conflicting record. Retrieval filters by tenant, impacted source account, target event time, lower window boundary, and effective availability, then returns a stable order by event time, availability time, and transaction ID. The engine additionally requires POSTED history.

Coverage is a separate trusted declaration per tenant and account, with an effective interval and `known_at` timestamp. The store never equates an empty query result with complete history. Coverage declarations are immutable and can be known only after their interval ends. The engine evaluates known intervals at the decision cutoff; full, partial, and unknown coverage are distinct. A future declaration cannot rewrite an earlier decision result.

This component does not persist data, coordinate writers, verify upstream completeness, authorize real tenants, encrypt data at rest, or provide a distributed feature store. Any production replacement needs source authorization, historical corrections/quarantine, versioned coverage attestations, retention, privacy controls, and the same point-in-time query contract. Redis, PostgreSQL, Kafka, and online serving infrastructure are outside Increment 3.

Mutable source lifecycle status is a remaining contract gap: the reference transaction has no separate status-observation time. A production ingestion path must represent each status as known at its availability time and must not overwrite earlier replay snapshots with a final later status.
