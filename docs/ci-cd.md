# CI/CD — Publishing and Validation Pipelines

Two conceptually distinct pipelines are involved in maintaining this public
showcase. Only the second one runs inside this repository; the first runs in
the private source repository and is described here for transparency.

## 1. Private publishing pipeline (runs in the private source repository)

This pipeline is responsible for producing the content of this repository.
It never runs here — it is described so that visitors understand how this
repository's content is produced and kept in sync with the private source.

Characteristics:

- **Manual trigger only** — publishing is a deliberate action, not an
  automatic side effect of routine development commits.
- **Explicit confirmation required** before any content is pushed.
- **Security checks** run against the allowlisted public content before
  anything is published, using the same validator described below
  ([`ci/validate_public_tree.py`](../ci/validate_public_tree.py)) — disallowed
  file types, sensitive patterns, missing required files, local paths, and
  forbidden references are all checked before any staging or push happens.
- A **clean staging copy** of the allowlisted public content is built from
  scratch on every run.
- Only that staging copy is published — no other part of the private
  repository is ever touched.
- The public repository's history is **flattened to a single commit** on
  every publish. No private commit history, branches, or metadata are ever
  transferred here.

No secret values, tokens, or credentials used by that pipeline are ever
exposed in this repository or in its history.

## 2. Public CI pipeline (runs in this repository)

A lightweight workflow ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))
validates the contents of this repository on its own, independent of the
private pipeline above. On every push and pull request to `main`, it:

- Installs the dependencies listed in `requirements-demo.txt`.
- Compiles the Python files under `demo/`, `ci/`, and `tests/` to catch
  syntax errors.
- Validates that `demo/synthetic_transaction_example.json` is well-formed
  JSON.
- Runs [`ci/validate_public_tree.py`](../ci/validate_public_tree.py) — the
  same security validator used by the private publishing pipeline — against
  the whole repository (required files, disallowed extensions, `.env` files,
  file size limits, secret-like patterns, local paths, forbidden institutional
  references, and private-repository references).
- Runs the unit tests under `tests/` (`unittest`, no real network requests).

This public pipeline requires **no secrets and no access to production
systems, models, or data**. It operates only on what is already present in
this repository. It validates the **repository's own hygiene** — it does
**not** validate any trained model, its performance, real fraud detection
behavior, production infrastructure, or regulatory compliance, none of which
are present here.

## What is intentionally not described here

This document does not detail how the private publishing pipeline
authenticates to push to this repository, nor any procedure for obtaining or
using its credentials. That is out of scope for a public document.
