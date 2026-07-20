# Fraud Detection Demo Platform

[![Public demo CI](https://github.com/karim9191804/fraud_detection-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/karim9191804/fraud_detection-demo/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-standalone%20demo-009688)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-34%20passing-brightgreen)](tests/)
[![Public tree](https://img.shields.io/badge/public%20tree-validated-brightgreen)](ci/validate_public_tree.py)

> CI is fully automated through GitHub Actions. Repository publication is
> controlled. The demo API is not automatically deployed to a public cloud
> service.

*A sanitized end-to-end showcase for transaction risk analysis, graph-based
behavioral signals, configurable business rules, REST APIs, operational
dashboards, and CI/CD.*

> **Sanitized public demonstration.**
> No production models. No real datasets. No operational AML rules.
> No real decision thresholds. No real fusion weights.
> Demonstration only — not intended for production or compliance decisions.

---

## 1. Project Overview

This repository demonstrates the design of an end-to-end transaction risk
platform combining:

- transaction input validation
- feature processing
- tabular risk signals
- graph and behavioral signals
- configurable business rules
- decision and risk aggregation
- REST API interaction
- dashboard and operational monitoring
- secure CI/CD publication

It is a public, cleaned-up showcase of a larger private implementation — it
does not distribute that implementation in full.

## 2. Two Independent Demo Modes

This repository contains **two unrelated ways** to explore this platform's
shape. They must never be confused with one another — see
[`docs/security-boundary.md`](docs/security-boundary.md) for the full
boundary between them.

| | **Mode 1 — Standalone demo** | **Mode 2 — Reference clients** |
|---|---|---|
| Location | [`src/fraud_demo/`](src/fraud_demo/) | [`demo/`](demo/) |
| Runs against | Nothing — fully local, in-process | An authorized private deployment (not included here) |
| Decision logic | `DemoFraudEngine` — entirely fictional, self-contained | The real private system (not visible from this repository) |
| Network access needed | None | Yes, to a deployment you control |
| Credentials needed | None | A demo API key for that deployment |
| Try it now | `.\scripts\run_demo.ps1` | Only works if you already have authorized access |

Mode 1 is the fastest way to see something working from this repository
alone. Mode 2 exists to document how a client integrates with the private
API's contract, for people who already have access to a real deployment.

## 3. What This Repository Demonstrates

This repository currently contains:

- a **standalone, self-contained demo API** (`src/fraud_demo/`) with a
  fictional `DemoFraudEngine`, runnable entirely offline (see
  [`docs/architecture.md`](docs/architecture.md#standalone-demo-architecture-mode-1))
- sanitized Python reference clients for interacting with an authorized
  private deployment (see [`demo/`](demo/))
- support for synthetic transaction examples
- filtered dashboard screenshots (see [`screenshots/`](screenshots/))
- high-level architecture documentation (see [`docs/architecture.md`](docs/architecture.md))
- CI/CD documentation (see [`docs/ci-cd.md`](docs/ci-cd.md))
- security boundary documentation (see [`docs/security-boundary.md`](docs/security-boundary.md))
- a lightweight public CI workflow (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml))
  that validates Python syntax, the synthetic JSON example, dependency
  installation, unit tests, and this repository's own security limits — it
  does not validate any real model, its performance, or production behavior

## 4. Public Scope and Security Boundary

| Publicly demonstrated | Not distributed |
|---|---|
| Standalone `DemoFraudEngine` (fictional) | Trained models |
| High-level architecture | Model weights |
| Reference demo clients | Datasets |
| Synthetic requests | Training pipelines |
| Filtered screenshots | Internal decision rules |
| Public documentation | Operational AML rules |
| Secure publication approach | Real decision thresholds |
| | Real fusion / ensemble weights |
| | Production configurations |
| | Private service topology |
| | Private repository history |

See [`docs/security-boundary.md`](docs/security-boundary.md) for more detail.

## 5. End-to-End Transaction Flow (Private System — Conceptual)

```
Synthetic Transaction
   → Input Validation
   → Feature Processing
   → Tabular / Graph / Behavioral / Rule Signals
   → Decision and Risk Aggregation
   → REST API
   → Dashboard and Monitoring
```

This is a simplified, conceptual representation of the **private** system.
See [`docs/architecture.md`](docs/architecture.md) for the full description,
and for the separate, much simpler diagram of the standalone demo (Mode 1).

## 6. High-Level Architecture (Private System — Conceptual)

```mermaid
flowchart TD
    A[Synthetic Transaction] --> B[Input Validation]
    B --> C[Feature Processing]
    C --> D1[Tabular Risk Signals]
    C --> D2[Graph and Behavioral Signals]
    C --> D3[Configurable Business Rules]
    D1 --> E[Decision and Risk Aggregation]
    D2 --> E
    D3 --> E
    E --> F[REST API]
    F --> G[Dashboard and Operational Monitoring]
```

## 7. Core Capabilities

- Standalone, self-contained fictional decision engine (`DemoFraudEngine`)
- Synthetic transaction submission
- Authenticated API interaction (Mode 2, against an authorized deployment)
- Risk-oriented transaction processing
- Multi-signal decision architecture
- Dashboard visualization
- Sanitized operational demonstration
- Controlled CI/CD publication

This repository does not claim certified regulatory compliance, real
banking operation, 24/7 availability, an SLA, verified performance metrics,
cloud deployment, guaranteed real-time detection, or full production
readiness.

## 8. Repository Structure

```
fraud_detection-demo/
├── .github/
│   └── workflows/
│       └── ci.yml
├── ci/
│   └── validate_public_tree.py
├── demo/                          # Mode 2 — reference clients
│   ├── check_demo_auth.py
│   ├── send_10_transactions.py
│   └── synthetic_transaction_example.json
├── docs/
│   ├── architecture.md
│   ├── demo-guide.md
│   ├── ci-cd.md
│   └── security-boundary.md
├── screenshots/
├── scripts/
│   └── run_demo.ps1               # Mode 1 launcher
├── src/
│   └── fraud_demo/                # Mode 1 — standalone demo API
│       ├── __init__.py
│       ├── api.py
│       ├── engine.py
│       ├── schemas.py
│       ├── settings.py
│       └── synthetic_data.py
├── tests/
│   ├── test_demo_api.py
│   ├── test_demo_clients.py
│   └── test_demo_engine.py
├── .env.demo.example
├── .gitignore
├── LICENSE
├── README.md
├── SECURITY.md
└── requirements-demo.txt
```

## 9. Mode 1 — Standalone Demo (Try It Now, No Setup Required)

Everything here runs on your own machine. No network access, no
credentials, no private deployment.

```powershell
.\scripts\run_demo.ps1
```

This creates a local virtual environment, installs
[`requirements-demo.txt`](requirements-demo.txt), and starts the demo API
at `http://127.0.0.1:8000`.

Once running, try it:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/demo/info

Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{"transaction_id":"DEMO-TX-0001","amount":1250.0,"source_account":"DEMO-SRC-001","destination_account":"DEMO-DST-001","is_new_device":true}'
```

See [`docs/demo-guide.md`](docs/demo-guide.md) for the full walkthrough,
including all illustrative scenarios, and
[`src/fraud_demo/settings.py`](src/fraud_demo/settings.py) for the
disclaimer covering every fictional parameter used here.

## 10. Mode 2 — Reference Clients (Requires Authorized Access)

The scripts in [`demo/`](demo/) read their configuration from command-line
arguments or the following environment variables (arguments take priority).
A ready-to-copy template is provided in
[`.env.demo.example`](.env.demo.example).

| Variable | Purpose | Example |
|---|---|---|
| `FRAUD_DEMO_API_URL` | Base URL of the demo API deployment | `FRAUD_DEMO_API_URL=https://demo-api.example.com` |
| `FRAUD_DEMO_API_KEY` | API key exchanged for a demo token | `FRAUD_DEMO_API_KEY=replace-with-an-authorized-demo-key` |
| `FRAUD_DEMO_TOKEN` | Reuse an existing bearer token instead of authenticating | *(optional)* |
| `FRAUD_DEMO_TIMEOUT_SECONDS` | HTTP timeout in seconds | `FRAUD_DEMO_TIMEOUT_SECONDS=15` |

**Never commit credentials, tokens, or local `.env` files.**

```bash
python demo/check_demo_auth.py --help
python demo/send_10_transactions.py --help
```

No token, password, or real URL is included in this repository — these
scripts do nothing useful unless you already have authorized access to a
private deployment. See [`docs/demo-guide.md`](docs/demo-guide.md) for the
full walkthrough.

## 11. Synthetic Transaction Example

```json
{
  "transaction_id": "DEMO-TX-0001",
  "source_account": "DEMO-SOURCE-001",
  "destination_account": "DEMO-DEST-001",
  "amount": 1250.00,
  "currency": "TND",
  "timestamp": "2026-01-01T10:30:00Z"
}
```

The exact request schema for Mode 2 depends on the authorized demo
environment you are connecting to. Mode 1 uses its own, independent schema
— see [`src/fraud_demo/schemas.py`](src/fraud_demo/schemas.py).

## 12. Standalone Public Demo Screenshots

Captured directly from the self-contained Mode 1 demo (`src/fraud_demo/`),
running locally against fully synthetic data only. No private system,
model, or deployment is involved in any of these.

<table>
<tr><td><img src="screenshots/standalone_01_swagger.png" width="420"></td><td>Interactive Swagger UI (<code>/docs</code>) listing the three demo endpoints.</td></tr>
<tr><td><img src="screenshots/standalone_02_health.png" width="420"></td><td><code>GET /health</code> — liveness check.</td></tr>
<tr><td><img src="screenshots/standalone_03_info.png" width="420"></td><td><code>GET /demo/info</code> — demo metadata and disclaimer.</td></tr>
<tr><td><img src="screenshots/standalone_04_allow.png" width="420"></td><td><code>POST /predict</code> — synthetic transaction resulting in an <strong>ALLOW</strong> decision.</td></tr>
<tr><td><img src="screenshots/standalone_05_review.png" width="420"></td><td><code>POST /predict</code> — synthetic transaction resulting in a <strong>REVIEW</strong> decision.</td></tr>
<tr><td><img src="screenshots/standalone_06_block.png" width="420"></td><td><code>POST /predict</code> — synthetic transaction resulting in a <strong>BLOCK</strong> decision.</td></tr>
</table>

## 13. Sanitized Private-System Showcase Screenshots

Filtered captures of the **private** operator dashboard, reviewed to
exclude internal identifiers, exact model weights, and infrastructure
details — see [`docs/security-boundary.md`](docs/security-boundary.md).
These are unrelated to the standalone demo above.

<table>
<tr><td><img src="screenshots/01_dashboard.png" width="420"></td><td>Real-time operational dashboard overview.</td></tr>
<tr><td><img src="screenshots/02_deposit_aml.png" width="420"></td><td>Review queue for a flagged deposit-type transaction.</td></tr>
<tr><td><img src="screenshots/03_deposit_expert_buttons.png" width="420"></td><td>Operator feedback controls with network context.</td></tr>
<tr><td><img src="screenshots/05_payment_ollama.png" width="420"></td><td>Natural-language audit report generated for a reviewed transaction.</td></tr>
<tr><td><img src="screenshots/07_fanout_graph_buttons.png" width="420"></td><td>Interactive network graph for a fan-out transaction pattern.</td></tr>
<tr><td><img src="screenshots/09_cycle_graph_buttons.png" width="420"></td><td>Interactive network graph for a circular transaction pattern.</td></tr>
</table>

## 14. CI/CD Strategy

- The source implementation is maintained in a private repository.
- Publication to this repository is manual and requires explicit
  confirmation.
- Disallowed artifacts are checked for before anything is published.
- A clean staging copy is built for every publish.
- Only the authorized public folder is published — nothing else.
- This repository's history is flattened on every publish.
- This repository is kept private during verification steps, prior to any
  public release.

No secret name or value used by that process is disclosed here. See
[`docs/ci-cd.md`](docs/ci-cd.md) for more detail.

## 15. Security Considerations

- No real transaction data is distributed.
- No trained model is distributed.
- No model weight is distributed.
- No operational AML rule is distributed.
- No real decision threshold is distributed.
- No real fusion or ensemble weight is distributed.
- No credential should ever be committed to this repository.
- Screenshots are filtered before publication.
- This public version is not designed for production use.

See [`SECURITY.md`](SECURITY.md) for reporting guidance.

## 16. Public Version Limitations

- No production models
- No training pipeline
- No datasets
- No private infrastructure
- No operational thresholds
- No guarantee of production performance
- Mode 2 requires an authorized demonstration environment; Mode 1 requires
  nothing beyond this repository

## 17. License

All Rights Reserved. See [LICENSE](LICENSE) for details.

## 18. Disclaimer

This repository is provided for demonstration purposes only, using
synthetic examples only. It is not a financial decision system, not a
compliance certification, and not production deployment guidance. The
standalone demo's `DemoFraudEngine` (Mode 1) uses entirely fictional rules,
parameters, and thresholds — see
[`src/fraud_demo/settings.py`](src/fraud_demo/settings.py).
