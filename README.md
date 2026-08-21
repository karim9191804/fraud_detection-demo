# Real-Time Fraud & AML Detection Platform

A production-oriented, event-driven platform for detecting fraud and
money-laundering patterns in real time — combining tabular ML, graph
neural networks, and rule-based AML checks behind a Kafka streaming
pipeline.

**The problem:** fraud can't be judged one transaction at a time.
A single payment can look perfectly ordinary in isolation while being
part of a laundering chain, a fan-out scheme, or a known bad-actor
network. Catching it requires combining transaction-level signals,
relationships between accounts, and known behavioral typologies — then
turning that into a clear, auditable operational decision (allow,
review, or block), not just a probability.

This repository is a **public reference implementation**: real,
runnable engineering code, packaged for a public demonstration — not a
certified banking system, and not connected to any real transaction
data. See "Public Demo Mode" below before drawing any conclusion about
predictive performance.

## Architecture at a glance

```mermaid
flowchart TD
    A[Transaction] --> B[FastAPI + Kafka]
    B --> C[Fraud / AML Engine]
    C --> D[Tabular ML]
    C --> E[Graph / GNN]
    C --> F[AML Rules]
    D --> G[Risk Fusion]
    E --> G
    F --> G
    G --> H[Decision Engine]
    H --> I["ALLOW / REVIEW / BLOCK"]
    I --> J[Explanation + Audit]
```

Full technical breakdown — including dedup/conflict handling and the
two-graph design — in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Key capabilities

- **Real-time event processing** — Kafka-based ingestion and scoring
- **Hybrid ML + graph detection** — tabular models fused with an active GNN
- **AML behavioral analysis** — rule-based checks over a persistent relationship graph
- **Idempotent transaction processing** — safe under at-least-once delivery
- **Conflict / dead-letter handling** — canonical transactions are never silently overwritten
- **Explainable decisioning** — SHAP + rule-based reasons, read-only
- **Persistent audit trail** — every decision is queryable, including after a restart
- **Restart / recovery behavior** — designed and verified, not assumed
- **Operational metrics** — Prometheus-compatible `/metrics` endpoint

> ## Public Demo Mode
> The model artifacts shipped in this repository are **synthetic and
> untrained** — generated from random data, included only so the
> pipeline runs end-to-end. **Predictions from this public demo carry
> no predictive meaning and must not be read as model performance.**
> No private datasets or real trained weights are distributed here.
> Full detail: ["Model weights"](#model-weights) below.

---

## Why this architecture?

| Signal | Handled by | Because |
|---|---|---|
| Transaction-level risk (amount, timing, velocity) | Tabular ML (LightGBM + XGBoost) | Individually anomalous transactions have learnable, feature-level patterns |
| Relationship / structural risk | Graph + active GNN | Some risk only shows up in *who a transaction connects to*, not its own fields |
| Known AML typologies | AML rules + persistent graph | Structuring, fan-out, fan-in, and cycles are known patterns best caught with explicit rules and long-lived memory, not per-transaction inference |
| Operational action | Decision Engine | A risk score isn't a decision — it has to become ALLOW / REVIEW / BLOCK, with rules able to override the ML score when a known pattern is confirmed |
| Accountability | Explainability + Audit | Every decision must be traceable to *why*, not just *what* |

**Two graph mechanisms, two different jobs — not a duplicate:**

- **Sliding graph** — a short, bounded window of recent activity, feeding the active GNN's real-time score.
- **Streaming AML graph** — longer-lived, persistent relationship memory, used specifically for fan-in/fan-out/cycle detection, since these patterns can unfold over far more transactions than a bounded window could ever hold. Naive eviction here was found to break delayed-cycle detection — this is a deliberate tradeoff, documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## How a transaction flows

1. **API validates input** — JWT auth, and `amount` must be a finite number.
2. **Transaction enters Kafka.**
3. **Dedup/conflict gate runs before any scoring.**
4. **DUPLICATE** (same `tx_id`, same identity) — stops, no repeated state mutation.
5. **CONFLICT** (same `tx_id`, different identity) — dead-lettered; the canonical transaction is preserved unchanged.
6. **NEW** transaction enters the feature/scoring pipeline.
7. Tabular ML and graph/GNN signals are computed.
8. AML rules and persistent graph context are evaluated.
9. **Decision Engine** returns `ALLOW` / `REVIEW` / `BLOCK`. A qualifying AML hard rule can independently trigger `FRAUD`/`BLOCK`, regardless of the fused ML score.
10. An explanation and a persistent audit record are produced.

### Illustrative example

*Conceptual walkthrough — not a model-performance demonstration.*

```
TX_001 → VALID → NEW
       → { ML signal | Graph signal | AML signal }
       → Decision Engine
       → REVIEW
       → Explanation + Audit record persisted
```

## What the platform demonstrates

| Scenario | Behavior |
|---|---|
| Normal transaction | Full processing path, end to end |
| Duplicate `tx_id` | Ignored before any re-scoring or state mutation |
| Conflicting duplicate | Detected, canonical transaction preserved, routed to dead-letter |
| Suspicious graph cycle | Structural AML signal generated, independent of the model score |
| `NaN` / `Infinity` amount | Rejected with `422` before reaching Kafka |
| Pipeline restart | Persisted graph state (fan-out/fan-in/cycle memory) remains usable |

## Engineering decisions

| Decision | Reasoning |
|---|---|
| Kafka at-least-once semantics | Requires — and gets — an explicit dedup gate, not an assumption of exactly-once |
| Duplicate redelivery | Recognized and ignored; zero repeated processing or state mutation |
| Conflicting redelivery | Canonical transaction preserved; conflicting copy dead-lettered, never silently dropped or overwritten |
| GNN scoring graph | Deliberately bounded — tractable real-time inference |
| AML relationship graph | Deliberately persistent — needed for patterns spanning many transactions |
| Invalid numeric input | Rejected before Kafka, not after — bad data never enters the stream |
| Explainability | Formats already-computed signals; never re-scores or influences the decision |
| Audit | Persistent, queryable trace of every decision, including after a restart |

## Model weights

**This repository does not include any trained model weights.**

| | |
|---|---|
| Public model artifacts | **Synthetic** — generated from random data |
| Trained | **No** |
| Purpose | Runtime / interface compatibility only |
| Performance claim | **None** |
| Private datasets | Not distributed |
| Real trained weights | Not distributed |

`outputs/models/` contains 7 small placeholder files (`fusion_bundle_v8_gnn.pkl`, `lgbm_behavioral.txt` + `lgbm_behavioral_cols.json`, `xgboost_aml.json` + `xgboost_aml_cols.json`, `xgboost_ieee.json` + `xgboost_ieee_cols.json`) — none fit on any real, private, or third-party dataset. Their only job is to satisfy hard-required loaders so the pipeline runs end-to-end. `gnn_aml.pt` isn't shipped at all — the code's own built-in fallback (random initialization, logged clearly) handles its absence, which is existing behavior, not something added for this snapshot. The AML detector similarly falls back to a documented default threshold, and SHAP explainability is skipped where its dependency is unavailable.

With untrained, randomly-fit weights, expect largely uniform, non-discriminating output — that's expected, not a bug. Public predictions must never be read as evidence of the private models' performance.

## Tech stack

| Purpose | Technology |
|---|---|
| Streaming | Kafka |
| API | FastAPI, Pydantic |
| ML | LightGBM, XGBoost |
| Graph / GNN | PyTorch, PyTorch Geometric (HybridGAT) |
| Explainability | SHAP |
| Persistence | SQLite (default), PostgreSQL-compatible |
| Observability | Prometheus-compatible `/metrics`, `/health` |
| Deployment | Docker Compose |
| Testing / CI | pytest, GitHub Actions |

## Quick start

```bash
git clone https://github.com/karim9191804/fraud_detection-demo.git
cd fraud_detection-demo

cp .env.example .env
# edit .env and set FRAUD_API_KEY / JWT_SECRET_KEY to your own values
# (never commit .env — no fallback credential is provided)

docker compose build
docker compose up -d
```

**Health check:**

```bash
curl http://localhost:8000/health
```

Expected shape:

```json
{
  "status": "ok",
  "kafka_reachable": true,
  "models": { "fusion_bundle_ieee": true, "...": "..." },
  "auth_required": true
}
```

**Send a transaction:**

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"api_key":"<your FRAUD_API_KEY>"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

curl -s -X POST http://localhost:8000/transactions \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{
        "tx_id": "DEMO_001",
        "account_from": "ACC_A",
        "account_to": "ACC_B",
        "amount": 42.50,
        "timestamp": "2026-01-01T12:00:00Z",
        "merchant": "Grocery Store"
      }'
```

Returns `202 accepted` immediately — scoring happens asynchronously on
the Kafka consumer side.

**Get the decision:**

```bash
curl -s http://localhost:8000/transactions/DEMO_001 \
  -H "Authorization: Bearer $TOKEN"
```

Returns the decision (`LEGIT`/`SUSPECT`/`FRAUD`), the action
(`ALLOW`/`REVIEW`/`BLOCK`), and the explanation trail. Remember: with
the synthetic public weights, any probability in the response is
illustrative, not a real fraud-detection signal.

**Metrics:**

```bash
curl http://localhost:8000/metrics
```

## Dedup / conflict

- Re-sending the exact same `tx_id` with the exact same transaction
  identity (same accounts/amount/currency) is a no-op — it's recognized
  as a redelivery and ignored, with zero additional state mutation. This
  holds even across a process restart.
- Sending the same `tx_id` with a **different** identity (different
  accounts/amount) is treated as a conflict: it is dead-lettered, and the
  original transaction's decision is preserved unchanged.

## Explainability

Each decision carries a SHAP-based feature attribution (when SHAP is
available) plus rule-based reasons (which AML/BCT rule fired, if any).
Explanations are strictly read-only — they describe the decision, they
never influence it.

## Security

- JWT bearer authentication is required by default (`AUTH_REQUIRED=true`).
- `amount` is validated to be a finite number — `NaN`/`Infinity` are
  rejected with `422` before anything reaches Kafka.
- No secret of any kind is committed to this repository. Copy
  `.env.example` to `.env` and set your own values — never commit `.env`.

See [`SECURITY.md`](SECURITY.md) for vulnerability reporting.

## Tests

```bash
pytest tests/
```

See [`tests/`](tests/) for what's included and why.

## Documentation

| Doc | What's in it |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Full technical architecture — the engineering deep dive |
| [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) | Explicit, honest tradeoffs and debt |
| [`SECURITY.md`](SECURITY.md) | Responsible-use and vulnerability-reporting information |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history |
