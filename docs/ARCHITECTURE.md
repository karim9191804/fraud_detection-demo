# Architecture

For the simplified, recruiter/manager-oriented view, see the top of
[`README.md`](../README.md). This document is the engineering deep
dive: the full technical flow, the reasoning behind each component,
and the distinction between the two graph mechanisms.

## Why this architecture?

Fraud detection isn't one problem — it's three, layered:

- **Transaction-level risk** (is this transaction itself anomalous?) —
  handled by tabular ML, which learns feature-level patterns.
- **Relationship / structural risk** (who does this transaction connect
  to?) — handled by a graph + active GNN, since this signal doesn't
  exist in a flat feature vector.
- **Known AML typologies** (structuring, fan-out, fan-in, cycles) —
  handled by deterministic rules over a persistent relationship graph,
  because these patterns are well-understood domain knowledge, not
  something worth re-learning per transaction.

`DecisionEngine` then converts these combined signals into an
operational action (`ALLOW`/`REVIEW`/`BLOCK`), and `Explainability` +
`Audit` make every decision traceable after the fact.

## Full technical flow

```
Transaction
    ↓
API Validation (JWT auth, finite-amount enforcement)
    ↓
Kafka
    ↓
Dedup / Conflict Gate
    ↓
Feature Engineering
    ↓
┌─────────────┬─────────────┐
│ Tabular ML  │ Sliding GNN │
│ (LGBM+XGB)  │ (HybridGAT) │
└──────┬──────┴──────┬──────┘
       └──────┬───────┘
              ↓
           ML Fusion
              ↓
       AMLDetector (rule-based + model-based AML checks)
              ↓
   Streaming AML Graph (fan-out / fan-in / cycle detection)
              ↓
      Unified Risk Score
              ↓
      DecisionEngine (LEGIT/SUSPECT/FRAUD → ALLOW/REVIEW/BLOCK)
              ↓
   Explainability (SHAP + rule reasons) + Audit (persistent, queryable)
```

## Components

- **API layer** (`src/api/transaction_api.py`) — FastAPI service. Validates
  incoming transactions (JWT bearer auth, finite-number enforcement on
  `amount`), publishes to Kafka, and exposes `GET /transactions/{tx_id}` to
  retrieve the asynchronously-produced decision.
- **Streaming pipeline** (`main_production_final.py` →
  `src/production/kafka_streaming.py`) — Kafka consumer that runs each
  transaction through the full scoring chain and persists the result.
- **Tabular ML** — LightGBM + XGBoost over a shared feature contract.
- **Active GNN** (`src/models/gnn_model.py`, HybridGAT) — scores each
  transaction against a **bounded sliding window** of recent activity —
  short-term structural context (who has this account interacted with
  recently), distinct from the AML graph below.
- **AMLDetector** (`src/production/aml_detector.py`) — combines a trained
  model score with deterministic AML/BCT rule checks (structuring,
  threshold bands).
- **Streaming AML Graph** (`src/production/streaming_aml_graph.py`,
  `src/production/sliding_graph_processor.py`) — a **long-retention**
  transaction graph (not windowed) used specifically for fan-out/fan-in/
  cycle detection, since these patterns can span long time ranges that a
  short sliding window would miss.
- **DecisionEngine** (`src/production/decision_engine.py`) — turns the
  unified risk score into a decision (LEGIT/SUSPECT/FRAUD) and an action
  (ALLOW/REVIEW/BLOCK).
- **Explainability** (`src/production/{explainability,shap_explainer}.py`)
  — SHAP-based feature attribution plus rule-based reasons, read-only
  (never influences the score itself).
- **Audit** (`src/production/audit_store.py`) — persistent, queryable
  decision trail (SQLite by default).

## Short-term graph vs. long-term AML graph

Two structurally different graphs coexist by design:

| | Active GNN window | Streaming AML Graph |
|---|---|---|
| Scope | Bounded sliding window of recent transactions | Unbounded, long-retention |
| Purpose | Local structural context for the GNN score | Fan-out / fan-in / cycle detection across time |
| Reset behavior | Windowed, naturally ages out | Persisted, survives restarts |

This split exists because naive eviction of the long-range graph was found
to destroy delayed-cycle detection (a laundering pattern that can unfold
over many transactions), while the GNN's own scoring window is
deliberately bounded for tractability.

## Real software path vs. public model artifacts

It's important to separate two independent things in this repository:

```
REAL SOFTWARE PATH                    PUBLIC MODEL ARTIFACTS
(genuine, unmodified engineering      (synthetic/untrained placeholders
 code — everything in the diagram      — see README.md "Model weights")
 above)
        │                                       │
        ▼                                       ▼
  API validation                     fusion_bundle_v8_gnn.pkl
  Kafka pub/sub                      lgbm_behavioral.txt
  Dedup/conflict gate                xgboost_aml.json
  Feature engineering                xgboost_ieee.json
  GNN/AML/graph orchestration        (+ their .json column-name files)
  DecisionEngine routing
  Explainability wiring              gnn_aml.pt — NOT shipped; the
  Audit persistence                  GNN's own built-in fallback
                                      (random init) handles its absence
```

**The software architecture and code above are real** — the same
engine that runs in the private deployment, unmodified. **The weights
these components load in this snapshot are not** — they're small,
randomly-generated placeholders whose only job is to let each loader
succeed so the pipeline runs end-to-end. This is why the public demo can
faithfully exercise every architectural property (dedup, conflict
handling, cycle detection, decision routing, audit, restart recovery)
while producing scores that carry no predictive meaning.
# Increment 5 candidate feature mapping

The schema-2 synthetic posting adapter and `BidirectionalFeatureEngine` are separate from the existing v1 adapter and 24-feature engine. Source configuration and result execution configuration have independent identities. The new candidate features require source-certified account history and selected posted observations as-of the decision; monetary totals stay in one currency. `FEATURESET_V2_SPECIFICATION.md` records conceptual dependencies and blocked uses. The bank-specific `SwissBankAdapter` remains unconfigured.
# Increment 6 dataset boundary

Public Kaggle dataset manifests live in `configs/datasets/manifests/`. They record metadata and mapping-file identity; measured PaySim, ULB and IBM file hashes are explicit. The restricted PaySim parser deliberately retains relative time and unknown currency. Schema-2 evaluation accepts synthetic `BankingPostingV2` plus `BankingFeatureResult` only with an explicit matching source binding and feed; the temporal splitter and Cold Start cohorts preserve schema-1 behavior. See `SCHEMA_V2_EVALUATION_COMPATIBILITY.md`. This is a research/evaluation contract boundary, not production scoring or bank data certification.

# Increment 7A benchmark boundary

`fraudguard.benchmark` adds source-specific public benchmark rows, FeatureSets, source-time partitions, fold-only preprocessing, metrics and disabled model adapters. It does not convert PaySim, ULB or IBM into bank-grade posting histories. `.gitattributes` pins byte-fingerprinted mapping and manifest JSON to LF checkouts. See `BENCHMARK_EVALUATION_PROTOCOL.md` and `TRAINING_READINESS_GATES.md`. No selected-dataset model is fitted or promoted.

The fitted preprocessor derives transformed names and vector positions from one ordered column schema. A later model artifact must preserve that exact schema for feature importance and explanations. At the end of 7A, history computation repeatedly copied and scanned prior rows; `BENCHMARK_SCALABILITY_PLAN.md` recorded the replacement requirements.

# Increment 7B.1 scalable preparation boundary

The quadratic history implementation is retained only as a small-fixture oracle. `benchmark.scalable` now externally orders untrusted source rows and emits strictly prior-bin features with SQLite-backed entity counters. `benchmark.indexed_store` and `fit_for_fold_indexed` prepare fold data on disk; `TrainingHistoryIndex` replaces repeated Cold Start history scans. `benchmark.pipeline` prepares disabled XGBoost/LightGBM plans and synthetic-only adapter tests. The Kaggle notebooks remain disabled, commercial and bank-grade gates remain closed, and GNN is deferred to Increment 8. See `SCALABLE_BENCHMARK_ENGINE.md` and `KAGGLE_TRAINING_RUNBOOK.md`.
