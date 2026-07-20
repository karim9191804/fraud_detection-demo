"""Demo-only illustrative parameters. These values do not correspond to the
private system, operational AML rules, regulatory thresholds, trained
models, or production decision logic.

Everything in this module is fictional and exists solely to make the
standalone public demo deterministic and self-contained. Do not use these
numbers, labels, or thresholds as a reference for any real fraud/AML
system.
"""

from __future__ import annotations

# Fixed seed so the synthetic demo data is reproducible run to run.
DEMO_SEED = 42

# Fictional risk-score cut points used only by DemoFraudEngine.
# NOT the private system's real decision thresholds.
ALLOW_MAX = 0.30
REVIEW_MAX = 0.70
# risk_score > REVIEW_MAX -> BLOCK

# Fictional per-signal weights used only to combine illustrative
# sub-scores below. NOT the private system's real fusion/ensemble weights.
SIGNAL_WEIGHTS = {
    "frequency": 0.25,
    "device": 0.25,
    "geography": 0.25,
    "network": 0.25,
}

API_TITLE = "Fraud Detection Demo API"
API_VERSION = "0.1.0-demo"

DEMO_DISCLAIMER = (
    "Demonstration only — not intended for production or compliance decisions."
)
