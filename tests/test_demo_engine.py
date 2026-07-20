"""Unit tests for DemoFraudEngine -- the fictional, self-contained scoring
logic used only by this public demo. Standard library only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from fraud_demo.engine import DemoFraudEngine  # noqa: E402
from fraud_demo.schemas import DemoTransactionRequest  # noqa: E402
from fraud_demo.synthetic_data import SCENARIOS, build_synthetic_transaction  # noqa: E402


class DemoFraudEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = DemoFraudEngine()

    def test_normal_scenario_allows(self):
        tx = DemoTransactionRequest(**build_synthetic_transaction("normal", index=1))
        score, reasons = self.engine.score(tx)
        self.assertEqual(self.engine.decide(score), "ALLOW")
        self.assertIn("no unusual signal detected", reasons)

    def test_unusual_frequency_flagged(self):
        tx = DemoTransactionRequest(**build_synthetic_transaction("unusual_frequency", index=2))
        score, reasons = self.engine.score(tx)
        self.assertIn("unusual frequency", reasons)
        self.assertGreater(score, 0)

    def test_new_device_flagged(self):
        tx = DemoTransactionRequest(**build_synthetic_transaction("new_device", index=3))
        _, reasons = self.engine.score(tx)
        self.assertIn("new device", reasons)

    def test_geo_inconsistency_flagged(self):
        tx = DemoTransactionRequest(**build_synthetic_transaction("geo_inconsistency", index=4))
        _, reasons = self.engine.score(tx)
        self.assertIn("geographic inconsistency", reasons)

    def test_network_concentration_flagged(self):
        tx = DemoTransactionRequest(**build_synthetic_transaction("network_concentration", index=5))
        _, reasons = self.engine.score(tx)
        self.assertIn("synthetic network concentration", reasons)

    def test_decide_boundaries(self):
        self.assertEqual(self.engine.decide(0.0), "ALLOW")
        self.assertEqual(self.engine.decide(0.30), "ALLOW")
        self.assertEqual(self.engine.decide(0.31), "REVIEW")
        self.assertEqual(self.engine.decide(0.70), "REVIEW")
        self.assertEqual(self.engine.decide(0.71), "BLOCK")
        self.assertEqual(self.engine.decide(1.0), "BLOCK")

    def test_all_scenarios_produce_valid_decision(self):
        for i, scenario in enumerate(SCENARIOS, start=1):
            tx = DemoTransactionRequest(**build_synthetic_transaction(scenario, index=i))
            score, _ = self.engine.score(tx)
            self.assertIn(self.engine.decide(score), ("ALLOW", "REVIEW", "BLOCK"))

    def test_reproducible_with_fixed_seed(self):
        tx1 = build_synthetic_transaction("unusual_frequency", index=7)
        tx2 = build_synthetic_transaction("unusual_frequency", index=7)
        self.assertEqual(tx1, tx2)

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            build_synthetic_transaction("not_a_real_scenario", index=1)


if __name__ == "__main__":
    unittest.main()
