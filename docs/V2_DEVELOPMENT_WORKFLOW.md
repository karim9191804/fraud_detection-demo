# V2 development workflow

Increment 1 scope: package foundation, versioned configuration and score interface, health and readiness routes, tests, and CI. Acceptance requires successful local tests and GitHub CI, a PR into `v2/swiss-banking`, and review before merge.

Use a dedicated feature branch for each later increment. Keep `main` unchanged. Review diffs and tracked paths before publishing. Record source provenance and a regression test for each migrated component. Install `requirements-foundation.lock` and then the local package with `pip install -e . --no-deps`. Run V2 checks with `python -m pytest tests/v2_foundation -q` and `python -m ruff check src/fraudguard tests/v2_foundation` in Python 3.11.

Do not use V1 model files, synthetic scores, real bank data, or unapproved external services in the V2 runtime. Push only reviewed non-confidential code. CI success and review are required before merge. Staging CD and continuous training are DEFERRED.
