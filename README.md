# Fraud & AML Detection Engine — Public Snapshot v1.0.0

A reference implementation of a real-time fraud and AML (anti-money
laundering) transaction-scoring engine: tabular ML, an active graph
neural network, rule-based AML compliance checks, and a persistent
transaction graph, wired end-to-end behind a FastAPI + Kafka streaming
pipeline.

This is a **proof-of-concept / research engineering snapshot** — not a
certified banking or production system. See "Model weights" and
`KNOWN_LIMITATIONS.md` below before drawing conclusions about real-world
accuracy.

## Public Demo Mode

This repository ships synthetic, untrained model artifacts solely to
exercise the complete software pipeline without distributing private
trained weights or training datasets (see "Model weights" below for
exactly which files and why).

**The probabilities and classifications produced by these placeholder
models are NOT representative of the validated private models and must
not be interpreted as model-performance results.**

The public demo is intended to demonstrate:

- system architecture
- API validation
- Kafka processing
- feature pipeline
- graph processing
- AML rule integration
- deduplication / conflict handling
- decision orchestration
- explainability plumbing
- audit / persistence
- restart / recovery behavior

It is **not** intended to reproduce the predictive performance of the
private trained models.

## Architecture

```
Transaction → API Validation (JWT, finite-amount check) → Kafka
    → Dedup / Conflict Gate → Feature Engineering
    → { Tabular ML (LightGBM + XGBoost), Active GNN (HybridGAT) }
    → ML Fusion → AMLDetector → Streaming AML Graph
    → Unified Risk Score → DecisionEngine (LEGIT/SUSPECT/FRAUD →
      ALLOW/REVIEW/BLOCK)
    → Explainability (SHAP + rules) + Audit (persistent, queryable)
```

Full breakdown, including the distinction between the GNN's short-term
sliding window and the long-retention AML graph: `docs/ARCHITECTURE.md`.

### Components

| Component | File | Role |
|---|---|---|
| API | `src/api/transaction_api.py` | Validates and accepts transactions, publishes to Kafka, serves decisions |
| Streaming pipeline | `main_production_final.py` | Kafka consumer, orchestrates scoring end-to-end |
| Tabular ML | `src/models/xgboost_model.py` | LightGBM + XGBoost fusion |
| Active GNN | `src/models/gnn_model.py` (HybridGAT) | Structural context over a bounded sliding window |
| AML detection | `src/production/aml_detector.py` | Trained-model score + deterministic AML/BCT rules |
| AML graph | `src/production/streaming_aml_graph.py` | Fan-out / fan-in / cycle detection (long-retention) |
| Decisions | `src/production/decision_engine.py` | Risk score → LEGIT/SUSPECT/FRAUD → ALLOW/REVIEW/BLOCK |
| Explainability | `src/production/{explainability,shap_explainer}.py` | SHAP + rule reasons, read-only |
| Audit | `src/production/audit_store.py` | Persistent decision trail |

## Model weights

**This repository does not include any trained model weights.** The
validated private models are the author's research/production artifacts
and are not published here (no license has been established for their
redistribution).

`outputs/models/` instead contains 7 small **synthetic, untrained
placeholder files** — generated from random data, fit for a handful of
boosting rounds purely so each loader succeeds:

| File | Synthetic? | Trained? | Purpose | Performance claim allowed? |
|---|---|---|---|---|
| `fusion_bundle_v8_gnn.pkl` | YES | NO | runtime/interface compatibility | NO |
| `lgbm_behavioral.txt` + `lgbm_behavioral_cols.json` | YES | NO | runtime/interface compatibility | NO |
| `xgboost_aml.json` + `xgboost_aml_cols.json` | YES | NO | runtime/interface compatibility | NO |
| `xgboost_ieee.json` + `xgboost_ieee_cols.json` | YES | NO | runtime/interface compatibility | NO |

None of them were fit on any real, private, or third-party dataset —
their sole purpose is to satisfy hard-required loaders in the code paths
below so the full pipeline runs end-to-end. The GNN (`gnn_aml.pt`) has no
placeholder — it isn't shipped at all, and the code's own built-in
fallback (random initialization, logged clearly) handles its absence.

Every scoring component was already built to degrade gracefully when a
weights file is absent — this is existing behavior, not something added
for this snapshot:

- The GNN falls back to random initialization (logged clearly) when
  `gnn_aml.pt` is absent.
- The AML detector falls back to a documented default threshold.
- SHAP explainability is skipped/disabled where its dependency is
  unavailable.

Running this repository as-is (`docker compose up`) gives you the full
pipeline mechanics — validation, Kafka streaming, dedup/conflict
handling, decision routing, explainability wiring, and audit — with
scores and decisions that are **illustrative of the mechanics only, not
representative of real fraud-detection accuracy.** With untrained,
randomly-fit weights, expect largely uniform, non-discriminating output
(e.g. most transactions routing toward the same decision) — that is
expected and not a bug.

## Running it

```bash
cp .env.example .env
# edit .env and set FRAUD_API_KEY / JWT_SECRET_KEY to your own values

docker compose build
docker compose up -d
```

Check health:

```bash
curl http://localhost:8000/health
```

## Sending a transaction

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

The endpoint returns `202 accepted` immediately — scoring happens
asynchronously on the Kafka consumer side.

## Getting the decision

```bash
curl -s http://localhost:8000/transactions/DEMO_001 \
  -H "Authorization: Bearer $TOKEN"
```

Returns the decision (`LEGIT`/`SUSPECT`/`FRAUD`), the action
(`ALLOW`/`REVIEW`/`BLOCK`), and the explanation trail.

## What the examples demonstrate

Since this snapshot runs on synthetic, untrained weights (see "Public
Demo Mode" above), the example scenarios below demonstrate **functional
properties of the pipeline**, not fraud-detection accuracy:

1. **API accepts a valid transaction** — `POST /transactions` with a
   well-formed body returns `202 accepted` and the transaction is
   published to Kafka.
2. **Invalid input is rejected before Kafka** — `amount: NaN` or
   `amount: Infinity` returns `422`, and nothing is published.
3. **The real Kafka consumer processes the message** — the transaction
   moves through feature engineering, the tabular/GNN/AML/graph
   components, and `DecisionEngine`, and a decision becomes retrievable
   via `GET /transactions/{tx_id}`.
4. **Duplicate detection** — re-sending the exact same `tx_id` with the
   same transaction identity is recognized as a redelivery and ignored,
   with zero additional state mutation — including across a process
   restart.
5. **Conflict detection** — re-sending the same `tx_id` with a
   **different** identity (different accounts/amount) is dead-lettered;
   the original transaction's decision is preserved unchanged.
6. **Cycle/fan-out/fan-in signal detection** — a chain of transactions
   that closes a loop between accounts (A→B→C→A) is picked up by the
   Streaming AML Graph as a structural signal, independent of the
   (synthetic) model score.
7. **Audit record persisted** — every processed transaction has a
   queryable record via `GET /transactions/{tx_id}`, including after a
   restart.

If you inspect a raw decision payload, any probability/score field it
contains is **illustrative output from synthetic placeholder models —
not representative of trained-model performance.**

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

## Limitations

See `KNOWN_LIMITATIONS.md` — single-worker only, process-local AML
velocity state (resets on restart), and a few others. None of them are
model-weight-related, since no weights ship here.

## Security

- JWT bearer authentication is required by default (`AUTH_REQUIRED=true`).
- `amount` is validated to be a finite number — `NaN`/`Infinity` are
  rejected with `422` before anything reaches Kafka.
- No secret of any kind is committed to this repository. Copy
  `.env.example` to `.env` and set your own values — never commit `.env`.

## Tests

```bash
pytest tests/
```

See `tests/` for what's included and why.
