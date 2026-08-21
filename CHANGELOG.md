# Changelog

## [1.0.0] — Public snapshot

First public release of the fraud/AML detection engine reference
implementation.

- Real-time transaction pipeline: FastAPI ingestion → Kafka → streaming
  consumer → multi-signal scoring → decision → explanation → audit.
- Idempotent, restart-safe deduplication with conflict detection
  (conflicting transactions are dead-lettered; the original is preserved).
- Tabular ML (LightGBM + XGBoost) fused with an active GNN (HybridGAT)
  scored over a bounded sliding window.
- AML detection architecture combining a model score with deterministic
  rule-based checks (structuring, threshold bands) — the model score
  comes from a synthetic, untrained placeholder in this public snapshot
  (see README.md "Model weights").
- A separate, long-retention transaction graph for fan-out/fan-in/cycle
  detection, distinct from the GNN's short-term scoring window.
- SHAP-based and rule-based explainability, wired to the real scoring
  path and confirmed read-only.
- Persistent, queryable audit trail.
- Input validation hardened against non-finite (`NaN`/`Infinity`) amounts.
- Ships without trained model weights — see `README.md` and
  `KNOWN_LIMITATIONS.md`.
