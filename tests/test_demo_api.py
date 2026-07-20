"""Unit tests for the standalone demo FastAPI app (src/fraud_demo/api.py).

Uses FastAPI's TestClient (in-process, no real network calls).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from fraud_demo.api import app  # noqa: E402
from fraud_demo.settings import DEMO_DISCLAIMER  # noqa: E402


class DemoApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["demo_mode"])

    def test_demo_info(self):
        resp = self.client.get("/demo/info")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["disclaimer"], DEMO_DISCLAIMER)
        self.assertEqual(set(body["decisions"]), {"ALLOW", "REVIEW", "BLOCK"})

    def test_predict_normal(self):
        tx = {
            "transaction_id": "DEMO-TX-TEST-1",
            "amount": 100.0,
            "currency": "USD",
            "source_account": "DEMO-SRC-1",
            "destination_account": "DEMO-DST-1",
        }
        resp = self.client.post("/predict", json=tx)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["transaction_id"], "DEMO-TX-TEST-1")
        self.assertIn(body["decision"], ("ALLOW", "REVIEW", "BLOCK"))
        self.assertTrue(body["demo_mode"])
        self.assertEqual(body["disclaimer"], DEMO_DISCLAIMER)

    def test_predict_new_device_flagged(self):
        tx = {
            "transaction_id": "DEMO-TX-TEST-2",
            "amount": 500.0,
            "source_account": "DEMO-SRC-2",
            "destination_account": "DEMO-DST-2",
            "is_new_device": True,
        }
        resp = self.client.post("/predict", json=tx)
        self.assertIn("new device", resp.json()["reasons"])

    def test_predict_rejects_negative_amount(self):
        tx = {
            "transaction_id": "DEMO-TX-TEST-3",
            "amount": -10.0,
            "source_account": "DEMO-SRC-3",
            "destination_account": "DEMO-DST-3",
        }
        resp = self.client.post("/predict", json=tx)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
