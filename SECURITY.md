# Security Policy

## Scope

This repository is a public snapshot of a private fraud/AML detection
engine: real, runnable source code (API, streaming pipeline, decision
engine, explainability), Docker packaging, and a reference test suite. It
runs in **demo mode** — see README.md — without the validated production
model weights, and is not connected to any real transaction data.

## Reporting a vulnerability

If you find a security issue in this repository's code (dependency
handling, input validation, authentication, Docker packaging), please
report it privately rather than opening a public issue. If this repository
has GitHub's private vulnerability reporting enabled, use the **"Report a
vulnerability"** option under the Security tab. Do not disclose publicly
until it has been reviewed.

## No support guarantee

This repository is provided as-is, for demonstration and evaluation
purposes. There is no guarantee of response time, ongoing maintenance, or
support.

## Not a production system

This is a proof-of-concept / research engineering snapshot, not a
certified banking or production system. Findings related to the private
production implementation (trained weights, live datasets, internal
deployment configuration — none of which are distributed here) are out of
scope, since that implementation cannot be inspected from this
repository's contents.
