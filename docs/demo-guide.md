# Demo Guide

This repository offers **two independent ways** to explore this platform.
Do not mix them up — they have different purposes, different
requirements, and different security postures. See
[`security-boundary.md`](security-boundary.md) for the full boundary.

| | Mode 1 — Standalone demo | Mode 2 — Reference clients |
|---|---|---|
| What it is | A self-contained FastAPI app with a fictional `DemoFraudEngine` | Reference clients for the *private* production API |
| Requires | Nothing beyond this repository | An authorized private deployment + API key |
| Network access | None (runs on `127.0.0.1`) | Yes, to a deployment you control |

---

## Mode 1 — Standalone Demo (`src/fraud_demo/`)

This is the fastest way to see something running from this repository
alone. Everything happens locally, in a single process, with fully
synthetic data.

### Prerequisites

- Python 3.10+
- No network access required
- No credentials required

### Run it

```powershell
.\scripts\run_demo.ps1
```

This script creates (or reuses) a local `.venv`, installs
[`requirements-demo.txt`](../requirements-demo.txt), and starts the demo
API at `http://127.0.0.1:8000`.

Prefer to run it manually?

```bash
pip install -r requirements-demo.txt
$env:PYTHONPATH = "src"   # PowerShell; use `export PYTHONPATH=src` on Linux/macOS
uvicorn fraud_demo.api:app --app-dir src --host 127.0.0.1 --port 8000
```

### Try the three endpoints

```powershell
# Liveness check
Invoke-RestMethod http://127.0.0.1:8000/health

# Demo metadata (name, version, disclaimer, possible decisions)
Invoke-RestMethod http://127.0.0.1:8000/demo/info

# Submit a synthetic transaction
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{
    "transaction_id": "DEMO-TX-0001",
    "amount": 1250.0,
    "source_account": "DEMO-SRC-001",
    "destination_account": "DEMO-DST-001",
    "is_new_device": true
  }'
```

### Illustrative scenarios

[`src/fraud_demo/synthetic_data.py`](../src/fraud_demo/synthetic_data.py)
generates fully synthetic transactions for five reproducible scenarios
(fixed seed):

| Scenario | What it illustrates | Typical `reasons` in the response |
|---|---|---|
| `normal` | No unusual signal | `no unusual signal detected` |
| `unusual_frequency` | High transaction count in the last hour | `unusual frequency` |
| `new_device` | Transaction from a device flagged as new | `new device` |
| `geo_inconsistency` | Source and destination countries differ | `geographic inconsistency` |
| `network_concentration` | Many counterparties fanning in/out | `synthetic network concentration` |

### Response shape

Every `POST /predict` response includes:

```json
{
  "transaction_id": "DEMO-TX-0001",
  "risk_score": 0.15,
  "decision": "ALLOW",
  "reasons": ["no unusual signal detected"],
  "demo_mode": true,
  "disclaimer": "Demonstration only — not intended for production or compliance decisions."
}
```

`decision` is always one of `ALLOW`, `REVIEW`, or `BLOCK`. The score
cut-points and per-signal weights that produce it are fictional and
centralized in
[`src/fraud_demo/settings.py`](../src/fraud_demo/settings.py) — see the
disclaimer at the top of that file.

### What Mode 1 is not

- It is **not** the private production decision engine.
- Its rules, weights, and thresholds are invented for this demo and do
  not reflect any real AML rule, regulatory threshold, or fusion weight.
- It loads no trained model, no dataset, and no configuration from the
  private implementation.

---

## Mode 2 — Reference Clients (`demo/`)

These illustrative client scripts demonstrate the request/response flow
of the **private** production API — they demonstrate the *shape* of the
interaction, not the detection logic itself, and they do nothing useful
without access to a real deployment.

> No public API endpoint is provided by this repository. You must point
> these scripts at an environment you have been given access to.

### Prerequisites

- Python 3.9+
- Dependencies from [`requirements-demo.txt`](../requirements-demo.txt):
  ```bash
  pip install -r requirements-demo.txt
  ```
- Access to a running deployment of the private API (not included in this
  repository) and a valid API key for that deployment.

### Configuration

Both scripts accept configuration as command-line arguments or environment
variables (arguments take priority). A ready-to-copy template is provided
in [`.env.demo.example`](../.env.demo.example) — copy it to `.env` locally
and fill in values for an environment you are authorized to use; never
commit `.env`.

| Variable | Purpose | Example |
|---|---|---|
| `FRAUD_DEMO_API_URL` | Base URL of the demo API deployment | `https://demo-api.example.com` |
| `FRAUD_DEMO_API_KEY` | API key exchanged for a demo token | *(provided by the deployment owner)* |
| `FRAUD_DEMO_TOKEN` | Reuse an existing bearer token instead of authenticating | *(optional)* |
| `FRAUD_DEMO_TIMEOUT_SECONDS` | HTTP timeout for requests | `15` |

`https://demo-api.example.com` is a placeholder, not a live endpoint —
replace it with the actual URL of an environment you are authorized to
use.

Run either script with `--help` for the full, current list of options:

```bash
python demo/check_demo_auth.py --help
python demo/send_10_transactions.py --help
```

### Step 1 — Check demo authentication

```bash
python demo/check_demo_auth.py --api-url https://demo-api.example.com --api-key <your-api-key>
```

This performs a health check and verifies that the API key can be
exchanged for a valid token. For security reasons, the token itself is
never printed, stored, or returned by this script — it only confirms
whether authentication succeeded or failed.

### Step 2 — Submit synthetic transactions

```bash
python demo/send_10_transactions.py --api-url https://demo-api.example.com --api-key <your-api-key>
```

This authenticates (or reuses a token passed via `--token` /
`FRAUD_DEMO_TOKEN`) and submits a configurable number of fully synthetic
transactions (`--count`, default 10, capped at 50), then prints a filtered
per-transaction result and a pass/fail summary. See
[`demo/synthetic_transaction_example.json`](../demo/synthetic_transaction_example.json)
for the minimal transaction shape used.

### Endpoints demonstrated

Only the endpoints actually exercised by the scripts in this repository:

- `GET /health` — deployment health check (no auth required).
- `POST /auth/token` — exchanges an API key for a bearer token.
- `POST /transactions` — submits a transaction and returns a decision
  outcome.

### Expected responses (high level)

- `/health` returns a status summary for the target deployment.
- `/auth/token` returns a bearer token and its expiry.
- `/transactions` returns a decision outcome for the submitted transaction.
  The exact response schema, scoring internals, and decision thresholds
  are part of the private production implementation and are not
  documented here.

### Common errors

| Symptom | Likely cause |
|---|---|
| `401` on `/auth/token` | Invalid or missing API key |
| `401` on `/transactions` | Missing or expired bearer token |
| Connection error / timeout | `FRAUD_DEMO_API_URL` not reachable, or no deployment running at that address |

### What Mode 2 is not

- These scripts require a private deployment to call against — there is
  no hosted public instance.
- All example transaction data is synthetic and illustrative.
- Response fields beyond what is shown in these scripts (internal scoring
  detail, explanation payloads, audit metadata) are not part of the
  public contract described here.
