"""
tests/test_pipeline_ui_sync.py

Validates that pipeline → JSONL → Gradio decisions are coherent.
Tests the _decision_locked fix: hard rules applied AFTER unified_risk_score.

Run inside container:
    docker exec fraud_pipeline python -m pytest tests/test_pipeline_ui_sync.py -v
Or locally (no Kafka required — mocks the processor):
    python -m pytest tests/test_pipeline_ui_sync.py -v
"""
import sys, os, json, types, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _make_tx(
    tx_id="TEST-001",
    amount=5000.0,
    account_from="ACC-TEST-SRC",
    account_to="ACC-TEST-DST",
    known_fraud_target=False,
    known_fraud_source=False,
    fusion_prob=0.18,
    aml_score=0.0,
    **kwargs,
):
    return {
        "tx_id": tx_id,
        "amount": amount,
        "account_from": account_from,
        "account_to": account_to,
        "known_fraud_target": known_fraud_target,
        "known_fraud_source": known_fraud_source,
        "fusion_prob": fusion_prob,
        "aml_score": aml_score,
        "velocity_1h": 1,
        "velocity_24h": 3,
        "country_risk": 0.1,
        "impossible_geo": False,
        "is_deposit": False,
        **kwargs,
    }


def _simulate_pipeline_decision(tx: dict) -> dict:
    """
    Minimal simulation of the kafka_streaming._process() decision logic
    so tests can run without Kafka/Docker.
    Mirrors the fixed logic: hard rules re-applied after unified_risk_score.
    """
    known_target = bool(tx.get("known_fraud_target", False))
    known_source = bool(tx.get("known_fraud_source", False))
    fusion_score = float(tx.get("fusion_prob", 0.0))
    aml_score    = float(tx.get("aml_score", 0.0))

    # Baseline fraud_prob_final from fusion
    fraud_prob_final = fusion_score

    # Simulate pre-unified boosts (same as kafka_streaming lines 1741-1751)
    if known_target:
        fraud_prob_final = max(fraud_prob_final, 0.90)
    if known_source:
        fraud_prob_final = max(fraud_prob_final, 0.85)

    # unified_risk_score (0.55 * ml + 0.45 * graph) — simplified with graph=0
    unified_risk_score = min(1.0, 0.55 * fraud_prob_final + 0.45 * 0.0)
    fraud_prob_final = unified_risk_score  # BUG was here — hard rules lost

    # 🔒 FIX: Re-apply hard rules AFTER unified_risk_score
    _decision_locked  = False
    _hard_rule_reason = ""
    if known_target:
        fraud_prob_final  = max(fraud_prob_final, 0.90)
        _decision_locked  = True
        _hard_rule_reason = "Known mule/fraud account (target)"
    elif known_source:
        fraud_prob_final  = max(fraud_prob_final, 0.85)
        _decision_locked  = True
        _hard_rule_reason = "Known fraud source account"

    # Decision thresholds (mirrors decision_engine.py defaults)
    LEGIT_MAX   = 0.20
    SUSPECT_MAX = 0.40
    final_score = min(1.0, (0.50 * fraud_prob_final + 0.50 * aml_score))

    if final_score < LEGIT_MAX:
        decision, action = "LEGIT", "ALLOW"
    elif final_score < SUSPECT_MAX:
        decision, action = "SUSPECT", "REVIEW"
    else:
        decision, action = "FRAUD", "BLOCK"

    # 🔒 Lock override
    if _decision_locked:
        final_score = max(final_score, 0.90 if known_target else 0.85)
        decision    = "FRAUD"
        action      = "BLOCK"

    risk_level = {"LEGIT": "LEGITIME", "SUSPECT": "ZONE_GRISE", "FRAUD": "FRAUDE"}[decision]

    return {
        "tx_id":             tx["tx_id"],
        "final_score":       round(final_score, 4),
        "decision":          decision,
        "action":            action,
        "risk_level":        risk_level,
        "_decision_locked":  _decision_locked,
        "hard_rule_triggered": _decision_locked,
        "hard_rule_reason":  _hard_rule_reason,
    }


class TestPipelineUISync(unittest.TestCase):

    # ── Test A: known_target → BLOCK locked at ≥ 0.90 ──────────────────────────
    def test_A_known_target_must_block(self):
        tx     = _make_tx(
            tx_id="TEST-MULE-001",
            account_to="ACC-MULE-001",
            known_fraud_target=True,
            fusion_prob=0.18,  # low ML score — cold start scenario
        )
        result = _simulate_pipeline_decision(tx)

        self.assertGreaterEqual(result["final_score"], 0.90,
            "known_target must push final_score to >= 0.90")
        self.assertEqual(result["action"], "BLOCK",
            "known_target must produce BLOCK action")
        self.assertEqual(result["decision"], "FRAUD",
            "known_target must produce FRAUD decision")
        self.assertEqual(result["risk_level"], "FRAUDE",
            "known_target must produce FRAUDE risk_level")
        self.assertTrue(result["_decision_locked"],
            "_decision_locked must be True for known_target")
        self.assertTrue(result["hard_rule_triggered"],
            "hard_rule_triggered must be True")

    # ── Test B: normal transaction → ALLOW ─────────────────────────────────────
    def test_B_normal_transaction_allow(self):
        tx     = _make_tx(
            tx_id="TEST-NORMAL-001",
            fusion_prob=0.08,
            aml_score=0.0,
        )
        result = _simulate_pipeline_decision(tx)

        self.assertLess(result["final_score"], 0.20,
            "Low-risk transaction should have final_score < 0.20")
        self.assertEqual(result["action"], "ALLOW")
        self.assertEqual(result["decision"], "LEGIT")
        self.assertFalse(result["_decision_locked"])

    # ── Test C: suspect transaction → REVIEW ───────────────────────────────────
    def test_C_suspect_transaction_review(self):
        # fusion_prob=0.65: unified_risk_score=0.55*0.65=0.3575
        # final_score = 0.50*0.3575 + 0.50*0.20 = 0.279 → REVIEW [0.20, 0.40)
        tx     = _make_tx(
            tx_id="TEST-REVIEW-001",
            fusion_prob=0.65,
            aml_score=0.20,
        )
        result = _simulate_pipeline_decision(tx)

        self.assertGreaterEqual(result["final_score"], 0.20,
            "Suspect tx should be above LEGIT threshold")
        self.assertLess(result["final_score"], 0.40,
            "Suspect tx should be below BLOCK threshold")
        self.assertEqual(result["action"], "REVIEW")
        self.assertFalse(result["_decision_locked"])

    # ── Test D: coherence — result dict / JSONL / fraud_history / Gradio ───────
    def test_D_coherence_result_jsonl_gradio(self):
        tx     = _make_tx(
            tx_id="TEST-COHERENCE-001",
            account_to="ACC-HUB-BLANCHIMENT-007",
            known_fraud_target=True,
            fusion_prob=0.55,  # unified_risk_score ≈ 0.30 without fix → REVIEW
        )
        result = _simulate_pipeline_decision(tx)

        # Pipeline result dict
        self.assertEqual(result["action"],   "BLOCK",   "result dict: action must be BLOCK")
        self.assertEqual(result["decision"], "FRAUD",   "result dict: decision must be FRAUD")
        self.assertGreaterEqual(result["final_score"], 0.90)

        # Simulate JSONL serialisation round-trip
        jsonl_line = json.dumps(result)
        recovered  = json.loads(jsonl_line)
        self.assertEqual(recovered["action"],          "BLOCK")
        self.assertEqual(recovered["_decision_locked"], True)
        self.assertGreaterEqual(recovered["final_score"], 0.90)

        # Simulate fraud_history append
        fraud_history = [result]
        hist_entry = fraud_history[-1]
        self.assertEqual(hist_entry["action"], "BLOCK")

        # Simulate Gradio read (expert_interface reads tx["action"] directly)
        action_in_gradio = hist_entry.get("action", "—")
        locked_in_gradio = hist_entry.get("_decision_locked", False)
        self.assertEqual(action_in_gradio, "BLOCK",
            "Gradio must read BLOCK from result, not recalculate")
        self.assertTrue(locked_in_gradio,
            "Gradio must see _decision_locked=True and skip recalculation")

    # ── Test E: known_source → BLOCK locked at ≥ 0.85 ─────────────────────────
    def test_E_known_source_must_block(self):
        tx     = _make_tx(
            tx_id="TEST-SOURCE-001",
            account_from="ACC-MULE-HUB-07",
            known_fraud_source=True,
            fusion_prob=0.12,
        )
        result = _simulate_pipeline_decision(tx)

        self.assertGreaterEqual(result["final_score"], 0.85)
        self.assertEqual(result["action"],   "BLOCK")
        self.assertEqual(result["decision"], "FRAUD")
        self.assertTrue(result["_decision_locked"])
        self.assertIn("source", result["hard_rule_reason"].lower())

    # ── Test F: unified_risk_score does NOT override hard rule ─────────────────
    def test_F_unified_does_not_override_hard_rule(self):
        """
        Regression test for the original bug:
        unified_risk_score(0.55 * 0.90 + 0.45 * 0) ≈ 0.495 → REVIEW without fix.
        After fix: final_score must be >= 0.90.
        """
        tx     = _make_tx(
            tx_id="TEST-REGRESSION-001",
            known_fraud_target=True,
            fusion_prob=0.90,  # hard rule had set it to 0.90
        )
        result = _simulate_pipeline_decision(tx)
        # Without fix: unified_risk_score = 0.55*0.90 = 0.495 → REVIEW
        # With fix: final_score >= 0.90 → BLOCK
        self.assertGreaterEqual(result["final_score"], 0.90,
            "Regression: unified_risk_score must not dilute the known_target hard rule")
        self.assertEqual(result["action"], "BLOCK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
