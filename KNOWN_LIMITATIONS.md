# Known Limitations

This is a proof-of-concept engineering snapshot, not a certified
production system. Honest inventory of current limitations:

### 1. No trained model weights included

This snapshot ships synthetic, untrained placeholder model artifacts
(see `README.md` — "Model weights") purely so the pipeline runs
end-to-end, plus code that degrades gracefully to a documented default
when a weights file is fully absent (random-initialized GNN, default AML
threshold — `gnn_aml.pt` has no placeholder). Scores and decisions are
illustrative of pipeline mechanics only, not of real fraud-detection
accuracy — do not interpret them as model-performance results.

### 2. Single-worker architecture

The streaming pipeline runs a single Kafka consumer thread — no
horizontal scaling in this snapshot. Multi-worker deployment would
additionally require a DB-level `UNIQUE(tx_id)` constraint (currently a
plain index) and externalized per-account state, neither of which is
implemented here.

### 3. Process-local AML velocity state

Per-account velocity counters used by AML/BCT rules are in-memory and are
reset on restart. The long-retention AML graph (fan-out/fan-in/cycle
detection) does persist across restarts.

### 4. SHAP explainability latency

Real SHAP `TreeExplainer` computation is a genuine, non-trivial share of
per-transaction latency. No further optimization has been attempted
without evidence it's needed.

### 5. Audit persistence backend

SQLite is the default audit backend. `AuditStore` supports swapping in
PostgreSQL if throughput requirements exceed what SQLite comfortably
handles.

### 6. Tabular feature reachability

This is a property of the architecture's real feature contract (only a
subset of its full feature set is genuinely responsive to live API
traffic — the rest are either optional or constant), documented here for
completeness. It does not describe the synthetic public weights, which
have no meaningful "training-time" statistics at all.

### 7. AML decision threshold not exhaustively re-validated

The AML threshold constant shipped in this architecture reflects the
private engineering system's training-time optimization; it is not
reproduced or re-validated by the synthetic public weights, since those
were never trained.

---

**None of the above are blockers for using this repository as a reference
implementation or demo.** They matter if you intend to move toward a real
production deployment with real trained weights.
