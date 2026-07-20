"""DemoFraudEngine -- a small, entirely fictional, self-contained decision
engine written specifically for this public demonstration.

It does not load any trained model, dataset, or configuration from the
private implementation. Its rules, weights, and thresholds are invented for
illustration only -- see settings.py for the disclaimer that applies to all
of them.
"""

from __future__ import annotations

from .schemas import DemoTransactionRequest
from .settings import ALLOW_MAX, REVIEW_MAX, SIGNAL_WEIGHTS


class DemoFraudEngine:
    """Illustrative, fully self-contained scoring engine.

    Exists only to give the standalone demo API something concrete to
    compute against. Uses simple, readable arithmetic instead of a trained
    model, and only ever sees synthetic input.
    """

    def score(self, tx: DemoTransactionRequest) -> tuple[float, list[str]]:
        reasons: list[str] = []
        signals = {"frequency": 0.0, "device": 0.0, "geography": 0.0, "network": 0.0}

        if tx.account_tx_count_last_hour >= 10:
            signals["frequency"] = min(1.0, tx.account_tx_count_last_hour / 30)
            reasons.append("unusual frequency")

        if tx.is_new_device:
            signals["device"] = 0.6
            reasons.append("new device")

        if tx.country_source != tx.country_destination:
            signals["geography"] = 0.5
            reasons.append("geographic inconsistency")

        if tx.counterparty_fanout_count >= 8:
            signals["network"] = min(1.0, tx.counterparty_fanout_count / 20)
            reasons.append("synthetic network concentration")

        risk_score = sum(signals[key] * SIGNAL_WEIGHTS[key] for key in signals)
        risk_score = round(min(1.0, risk_score), 4)

        if not reasons:
            reasons.append("no unusual signal detected")

        return risk_score, reasons

    def decide(self, risk_score: float) -> str:
        if risk_score <= ALLOW_MAX:
            return "ALLOW"
        if risk_score <= REVIEW_MAX:
            return "REVIEW"
        return "BLOCK"
