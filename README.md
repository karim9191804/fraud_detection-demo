# Coverage-Aware AML Detection — Public Showcase

**Coverage-Aware GNN + Ensemble ML for Anti-Money Laundering**
*IEEE Access (under submission): "Coverage-Aware Evaluation of Account-Risk-Enriched Graph Learning for Anti-Money Laundering Detection"*
*Authors: Karim Bettaieb, Afef Kacem — ENSIT, Université de Tunis*

---

> **This is a public showcase repository.** It presents the research findings, system
> architecture, and a live-demo walkthrough of a real-time fraud & AML detection system.
> The production pipeline, training code, and trained model weights are maintained in a
> **private** repository — full source is available upon reasonable request (research
> collaboration, thesis committee, recruiters). See [Contact](#contact).

---

## Central Finding

Account-risk enrichment (`dest_risk` + `src_risk`) is **not a robust architectural improvement** for GNN-based AML detection. Enrichment gain is jointly conditional on historical account coverage, graph construction, and evaluation protocol:

| Condition | src_risk coverage | ΔAUC | Interpretation |
|---|---|---|---|
| P1 — 5-fold GroupKFold | **0.0%** (by construction) | **0.000** | Cold-start collapse |
| P2 — warm-start multi-seed | ~45% | **−0.037** | No reliable gain |
| P2 — coverage sensitivity (max) | ~11.7% | **+0.002 ± 0.005** | Near-zero, within noise |
| P3 — LI-Small cold-start | ~0% | **0.000** | External confirmation |

Stacking (XGBoost + 64-d HybridGAT embeddings) is the most reliable route to graph-derived gain.

---

## Results Summary (IBM HI-Small_Trans AML Benchmark)

All results scoped to IBM AMLSim (HI-Small / LI-Small). AUC/F1 = 1.000 = contamination diagnostic, excluded from all valid claims.

| Model | Protocol | AUC | F1 | Notes |
|---|---|---|---|---|
| XGBoost tabular | P1 GroupKFold (5-fold) | **0.925 ± 0.031** | 0.588 ± 0.069 | Strongest model under strict evaluation |
| Fusion 85/15 | P1 GroupKFold (5-fold) | 0.923 ± 0.032 | 0.588 ± 0.068 | Recall = 0.684 vs 0.668 (XGB alone) |
| LightGBM | P1 GroupKFold (5-fold) | 0.713 ± 0.040 | 0.215 ± 0.052 | Behavioral view |
| HybridGAT base | P1 GroupKFold (5-fold) | 0.689 ± 0.048 | 0.209 ± 0.060 | Topology-only ceiling |
| HybridGAT + enrich. | P1 GroupKFold (5-fold) | 0.689 ± 0.047 | 0.209 ± 0.060 | Enrichment collapses (src_risk = 0%) |
| **XGBoost + GNN Stacking** | **P2 warm-start (seed 42)** | **0.843** | **0.531** | **64-d HybridGAT embed + 13 tabular feat.** |
| HybridGAT base | P2 warm-start (mean ± std) | 0.707 ± 0.003 | 0.221 ± 0.004 | Topology-only reference |
| GIN | P2 warm-start | 0.706 ± 0.006 | 0.221 ± 0.011 | Best topology-only GNN |
| XGBoost tabular | P3 LI-Small cold-start | 0.749 | 0.192 | Tabular fallback works |

Full protocol details, ablations, and the paper are covered by the IEEE Access submission.

---

## Architecture (high level)

```
Transaction
    │
    ▼
Feature Adapter (multi-schema: IEEE-CIS, IBM AML, BCT Tunisia, ACPR France)
    │
    ▼
AML Transaction Graph  (fan-out / fan-in co-occurrence edges)
    │
    ├──► XGBoost (structural view)
    ├──► LightGBM (behavioral view)
    └──► HybridGAT (Graph Attention Network) → embeddings + p_GNN
         │
         ▼
   Context-Aware Fusion (ensemble weighting, network-density-dependent)
         │
         ▼
   Decision Engine  →  ALLOW / REVIEW / BLOCK
         │
         ▼
   Audit Trail + SHAP + LLM Report + Real-time Streaming + Expert Feedback Loop
```

The full component-level design (exact fusion weights, thresholds, service topology,
retraining loop internals) is part of the private production repository and is not
reproduced here.

---

## Live System Walkthrough (screenshots)

The screenshots below are taken from the running expert compliance dashboard
(Gradio), showing the end-to-end decision flow for different transaction patterns.

| | |
|---|---|
| ![Dashboard overview](screenshots/01_dashboard.png) | Real-time compliance dashboard: live transaction counters, ALLOW/REVIEW/BLOCK breakdown, RLHF cycle status. |
| ![AML deposit review](screenshots/02_deposit_aml.png) | Expert review queue for a flagged structured deposit near the BCT declaration threshold. |
| ![Expert validation buttons](screenshots/03_deposit_expert_buttons.png) | Compliance officer feedback loop: confirm fraud / validate legitimate, with network graph context. |
| ![LLM audit report](screenshots/05_payment_ollama.png) | Natural-language audit report (LLM-generated) explaining a REVIEW decision for a BCT/CTAF auditor. |
| ![Fan-out network graph](screenshots/07_fanout_graph_buttons.png) | Interactive network graph for a detected fan-out pattern (one source → many destinations). |
| ![Cycle detection graph](screenshots/09_cycle_graph_buttons.png) | Interactive network graph for a detected circular transaction pattern (money-laundering cycle). |

---

## API Usage Examples

The [`demo/`](demo/) folder contains two illustrative Python scripts showing how a
client authenticates and submits transactions to the REST API (JWT auth flow, request
schema, example payloads for legitimate / suspicious / AML scenarios):

- [`demo/get_demo_token.py`](demo/get_demo_token.py) — fetches a JWT and prints ready-to-use `curl` examples.
- [`demo/send_10_transactions.py`](demo/send_10_transactions.py) — submits 10 varied transactions (legit payments, AML deposits near/above BCT thresholds, geo-impossible/velocity fraud cases).

These scripts require a running deployment of the full (private) pipeline — there is
no public API endpoint to call them against.

### Decision thresholds (published, part of the system's compliance contract)

| Score | Decision | Action |
|---|---|---|
| < 0.20 | LEGIT | ALLOW |
| 0.20 – 0.40 | SUSPECT | REVIEW |
| ≥ 0.40 | FRAUD | BLOCK |

### BCT thresholds (Tunisia AML declaration rules)

| Amount | Rule score |
|---|---|
| ≥ 8 000 TND | 0.75 |
| ≥ 30 000 TND | 0.90 |
| ≥ 50 000 TND | 0.95 |

---

## Compliance & Explainability

- **SHAP**: per-transaction top feature contributions (XGBoost + LightGBM views).
- **LLM audit report**: verbalizes SHAP signals + AML patterns for human auditors (REVIEW/BLOCK only). The LLM is not used for scoring or decision-making.
- **Audit trail**: immutable log per transaction, designed against BCT Circular 2021-06, ACPR, and FinCEN SAR frameworks.
- **No production or regulatory certification claim**: this is a research/PFE (Final Year Engineering Project) prototype, not a certified production system.

---

## Citation

```bibtex
@article{bettaieb2025aml,
  title   = {Coverage-Aware Evaluation of Account-Risk-Enriched
             Graph Learning for Anti-Money Laundering Detection},
  author  = {Bettaieb, Karim and Kacem, Afef},
  journal = {IEEE Access},
  year    = {2025},
  note    = {IBM AMLSim HI-Small benchmark; code available upon request}
}
```

---

## Contact

This project was developed as a Final Year Engineering Project (PFE) at ENSIT,
Université de Tunis. Full source (production pipeline, training code, reproducibility
scripts) is kept in a private repository and can be shared on request for research
collaboration, thesis evaluation, or recruitment purposes.

## License

All rights reserved. See [LICENSE](LICENSE).
