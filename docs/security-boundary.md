# Security Boundary — What Is and Isn't in This Repository

This document draws an explicit line between what this public showcase
repository contains and what remains in the private production
implementation.

## Two independent modes in this repository

This repository intentionally contains two unrelated things, and they
must never be confused with one another:

- **Mode 1 — Standalone demo** ([`src/fraud_demo/`](../src/fraud_demo/)):
  a small, self-contained FastAPI app with a fully fictional
  `DemoFraudEngine`. It runs entirely on your own machine, needs no
  network access, no credentials, and no private deployment. It does not
  import from, call, or otherwise depend on the private implementation in
  any way.
- **Mode 2 — Reference clients** ([`demo/`](../demo/)): illustrative
  Python scripts that show how a client would call the *private*
  production API, if you have been given authorized access to a real
  deployment. These scripts do not work without such a deployment, and no
  public deployment is provided by this repository.

## Publicly demonstrated

- A high-level, conceptual architecture overview (see
  [`architecture.md`](architecture.md)), including a diagram of the
  standalone demo (Mode 1) that is separate from the private system's
  conceptual flow.
- A self-contained, fictional decision engine (`DemoFraudEngine`) used only
  by the standalone demo — see the disclaimer at the top of
  [`src/fraud_demo/settings.py`](../src/fraud_demo/settings.py).
- Reference/illustrative demo clients showing how to call the private
  API (see [`demo-guide.md`](demo-guide.md)).
- Synthetic transaction data used only for illustration.
- Filtered screenshots of the operator dashboard, reviewed to exclude
  internal identifiers, exact model weights, and infrastructure details.
- General documentation (this repository's Markdown files).
- A lightweight public CI pipeline that validates this repository's own
  contents (syntax checks, required-file checks, sensitive-pattern checks).

## Not distributed

- Trained models and model weights.
- Datasets, real or synthetic-at-scale training data.
- The training and evaluation pipeline.
- Ensemble/fusion weights and aggregation logic.
- Internal decision rules and operational thresholds.
- **No operational AML rules** of any kind — the standalone demo's rules
  are invented for illustration and documented as such.
- **No real decision thresholds** — the values in
  [`src/fraud_demo/settings.py`](../src/fraud_demo/settings.py) are
  fictional cut-points chosen for the demo only.
- **No real fusion or ensemble weights** — the `SIGNAL_WEIGHTS` in the
  standalone demo do not correspond to any production weighting scheme.
- **No production model loading** — the standalone demo never loads a
  trained model file, checkpoint, or bundle of any kind.
- Production configuration (infrastructure, environment, deployment
  settings).
- Internal streaming/event-processing implementation.
- **No dependency on the private repository** — nothing in this
  repository, including `src/fraud_demo/`, imports, reads, or otherwise
  requires any file, module, or service from the private source
  repository.
- The private repository's commit history.
- Research write-ups, degree submissions, or scholarly publications of any kind.

## Why this boundary exists

The production implementation represents work that is not intended for
public distribution at this time. This repository exists to demonstrate the
system's design and interaction model without exposing that implementation.
If you need access beyond what is shown here — for evaluation, collaboration,
or other legitimate purposes — see the contact information in the main
[README](../README.md).
