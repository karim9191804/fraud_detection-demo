# Architecture — Public High-Level View

> This document describes a **simplified, public-facing view** of the system's
> conceptual architecture. It is intended to communicate how a transaction flows
> through the platform at a high level. It intentionally omits internal class
> names, exact decision thresholds, model weights, fusion formulas, and
> infrastructure topology, which are part of the private production
> implementation and are not distributed in this repository.

## Diagram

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

## Component responsibilities

**Synthetic Transaction**
Input record used for demonstration purposes (amount, parties, channel, and
contextual attributes). In this public repository, all example transactions
are synthetic — see [`demo-guide.md`](demo-guide.md).

**Input Validation**
Verifies that an incoming transaction record is well-formed and contains the
fields required for downstream processing before it enters the pipeline.

**Feature Processing**
Normalizes and derives the attributes used by the detection services below.
The internal feature set and encoding logic are part of the private
implementation.

**Tabular Risk Signals**
A family of models that evaluate transaction-level and account-level
attributes to produce a structured risk signal.

**Graph and Behavioral Signals**
A family of models that evaluate relational and behavioral patterns between
accounts (e.g., unusual connectivity or activity patterns) to produce a
complementary risk signal.

**Configurable Business Rules**
A rules layer that encodes domain-specific compliance logic. Rule
definitions and thresholds are environment-specific and are not published.

**Decision and Risk Aggregation**
Combines the signals above into a single risk outcome. The aggregation
method, weighting strategy, and exact thresholds are part of the private
production implementation.

**REST API**
The external interface through which transactions are submitted and
decisions are retrieved. See [`demo-guide.md`](docs/demo-guide.md) for the
publicly demonstrated client flow.

**Dashboard and Operational Monitoring**
An operator-facing interface for reviewing flagged transactions and
monitoring system activity. Screenshots of this interface are included in
[`screenshots/`](../screenshots/); the interface implementation itself is
not distributed.

## What this diagram represents

This is a **conceptual, public-safe simplification** of a larger system.
Production concerns such as event-driven processing, containerized services,
and a CI/CD pipeline exist around this flow, but their specific
implementation, configuration, and internal topology are not described here.
Full implementation details are available under a private repository upon
request — see the main [README](../README.md).

## Standalone demo architecture (Mode 1)

The diagram above describes the private system conceptually. It is
**not** what runs when you use this repository's standalone demo. The
demo (`src/fraud_demo/`) is a separate, much simpler, fully self-contained
implementation:

```mermaid
flowchart LR
    A[Synthetic transaction<br/>request] --> B["POST /predict<br/>(FastAPI, local)"]
    B --> C[DemoFraudEngine<br/>fictional rules]
    C --> D["risk_score + reasons"]
    D --> E["ALLOW / REVIEW / BLOCK<br/>+ disclaimer"]
```

Everything in this flow runs **locally, in a single process, on your own
machine**:

- No network call leaves your machine — there is no external API, no
  private deployment, and no authentication step.
- `DemoFraudEngine` ([`src/fraud_demo/engine.py`](../src/fraud_demo/engine.py))
  is a small, readable, entirely invented scoring function — not a trained
  model.
- All parameters it uses (score cut-points, per-signal weights) are
  centralized in [`src/fraud_demo/settings.py`](../src/fraud_demo/settings.py)
  and explicitly labeled as illustrative — see the disclaimer at the top
  of that file.
- All input data is synthetic, generated from a fixed seed
  ([`src/fraud_demo/synthetic_data.py`](../src/fraud_demo/synthetic_data.py)).

This is intentionally unrelated to, and does not share any code, data, or
configuration with, the private conceptual architecture described above.
See [`docs/security-boundary.md`](security-boundary.md) for the full list
of what this demo does and does not include.
