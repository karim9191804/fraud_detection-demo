"""
tests/test_demo_clients.py -- Unit tests for the public reference demo
clients. Standard library only (unittest + unittest.mock). No real network
requests are performed.
"""

from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
sys.path.insert(0, str(DEMO_DIR))

import check_demo_auth  # noqa: E402
import send_10_transactions as tx_client  # noqa: E402


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, ok=None):
        self.status_code = status_code
        self._json_data = json_data if json_data is not None else {}
        self.ok = ok if ok is not None else (200 <= status_code < 300)

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if not self.ok:
            raise tx_client.requests.exceptions.HTTPError(f"HTTP {self.status_code}")


class NormalizeApiUrlTests(unittest.TestCase):
    def test_strips_trailing_slash(self):
        self.assertEqual(check_demo_auth.normalize_api_url("https://demo-api.example.com/"), "https://demo-api.example.com")
        self.assertEqual(tx_client.normalize_api_url("https://demo-api.example.com/"), "https://demo-api.example.com")

    def test_leaves_clean_url_untouched(self):
        self.assertEqual(check_demo_auth.normalize_api_url("https://demo-api.example.com"), "https://demo-api.example.com")


class MissingApiUrlTests(unittest.TestCase):
    def test_check_demo_auth_rejects_missing_url(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("sys.argv", ["check_demo_auth.py"]):
            with self.assertRaises(SystemExit) as ctx:
                check_demo_auth.main()
            self.assertEqual(ctx.exception.code, 1)

    def test_send_transactions_rejects_missing_url(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("sys.argv", ["send_10_transactions.py"]):
            with self.assertRaises(SystemExit) as ctx:
                tx_client.main()
            self.assertEqual(ctx.exception.code, 1)


class TimeoutTests(unittest.TestCase):
    def test_timeout_defaults_to_float(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("sys.argv", ["check_demo_auth.py", "--api-url", "https://demo-api.example.com", "--api-key", "k"]):
            args = check_demo_auth.parse_args()
            self.assertIsInstance(args.timeout, float)
            self.assertEqual(args.timeout, check_demo_auth.DEFAULT_TIMEOUT_SECONDS)

    def test_timeout_can_be_overridden(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("sys.argv", ["check_demo_auth.py", "--api-url", "u", "--api-key", "k", "--timeout", "5"]):
            args = check_demo_auth.parse_args()
            self.assertEqual(args.timeout, 5.0)


class CountLimitTests(unittest.TestCase):
    def _run_with_count(self, count: int):
        argv = ["send_10_transactions.py", "--api-url", "https://demo-api.example.com",
                "--token", "fake-token-value", "--count", str(count), "--delay", "0"]
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.argv", argv):
            with mock.patch.object(tx_client, "submit_transaction", return_value={"http_status": 200, "status": "review"}):
                with self.assertRaises(SystemExit) as ctx:
                    tx_client.main()
                return ctx.exception.code

    def test_count_zero_rejected(self):
        self.assertEqual(self._run_with_count(0), 1)

    def test_count_above_max_rejected(self):
        self.assertEqual(self._run_with_count(tx_client.MAX_COUNT + 1), 1)

    def test_count_at_bounds_accepted(self):
        # A successful run exits 0 because submit_transaction is mocked to succeed.
        self.assertEqual(self._run_with_count(1), 0)
        self.assertEqual(self._run_with_count(tx_client.MAX_COUNT), 0)


class SyntheticTransactionTests(unittest.TestCase):
    def test_transaction_id_is_demo_prefixed(self):
        tx = tx_client.build_synthetic_transaction(7)
        self.assertTrue(tx["transaction_id"].startswith("DEMO-"))
        self.assertTrue(tx["source_account"].startswith("DEMO-"))
        self.assertTrue(tx["destination_account"].startswith("DEMO-"))

    def test_transaction_shape(self):
        tx = tx_client.build_synthetic_transaction(1)
        expected_keys = {
            "transaction_id", "source_account", "destination_account",
            "amount", "currency", "timestamp",
        }
        self.assertEqual(set(tx.keys()), expected_keys)
        self.assertIsInstance(tx["amount"], float)


class FilterPublicResponseTests(unittest.TestCase):
    def test_keeps_only_whitelisted_fields(self):
        raw = {
            "transaction_id": "DEMO-TX-0001",
            "status": "review",
            "internal_score": 0.874321,
            "model_weights": {"xgb": 0.5, "gnn": 0.5},
            "activated_rules": ["RULE_42"],
        }
        filtered = tx_client.filter_public_response(200, raw)
        self.assertEqual(filtered.get("transaction_id"), "DEMO-TX-0001")
        self.assertEqual(filtered.get("status"), "review")
        self.assertNotIn("internal_score", filtered)
        self.assertNotIn("model_weights", filtered)
        self.assertNotIn("activated_rules", filtered)

    def test_falls_back_on_unrecognized_shape(self):
        filtered = tx_client.filter_public_response(200, {"unexpected_field": 1})
        self.assertIn("not recognized", filtered["message"])

    def test_handles_non_dict_body(self):
        filtered = tx_client.filter_public_response(500, None)
        self.assertEqual(filtered["http_status"], 500)
        self.assertIn("not recognized", filtered["message"])


class TokenNeverPrintedTests(unittest.TestCase):
    def test_check_demo_auth_never_prints_token(self):
        secret_token = "super-secret-token-value-should-not-leak"
        fake_health = FakeResponse(200, {"status": "ok"})
        fake_token_resp = FakeResponse(200, {"access_token": secret_token})

        argv = ["check_demo_auth.py", "--api-url", "https://demo-api.example.com", "--api-key", "k"]
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.argv", argv):
            with mock.patch.object(check_demo_auth.requests, "get", return_value=fake_health), \
                 mock.patch.object(check_demo_auth.requests, "post", return_value=fake_token_resp):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    check_demo_auth.main()

        output = buffer.getvalue()
        self.assertNotIn(secret_token, output)
        self.assertIn("Authentication check completed successfully.", output)


class RequestExceptionHandlingTests(unittest.TestCase):
    def test_submit_transaction_handles_request_exception(self):
        with mock.patch.object(
            tx_client.requests, "post",
            side_effect=tx_client.requests.exceptions.ConnectionError("boom"),
        ):
            result = tx_client.submit_transaction("https://demo-api.example.com", "tok", 5.0, {"transaction_id": "DEMO-TX-0001"})
        self.assertEqual(result["http_status"], 0)
        self.assertIn("Network error", result["message"])

    def test_obtain_token_fails_cleanly_on_request_exception(self):
        with mock.patch.object(
            tx_client.requests, "post",
            side_effect=tx_client.requests.exceptions.ConnectionError("boom"),
        ):
            with self.assertRaises(SystemExit):
                tx_client.obtain_token("https://demo-api.example.com", "k", 5.0)


class AuthenticationStrategyTests(unittest.TestCase):
    def test_runs_with_provided_token_without_calling_auth_endpoint(self):
        argv = ["send_10_transactions.py", "--api-url", "https://demo-api.example.com",
                "--token", "provided-token", "--count", "1"]
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.argv", argv):
            with mock.patch.object(tx_client, "obtain_token") as mocked_obtain, \
                 mock.patch.object(tx_client, "submit_transaction", return_value={"http_status": 200, "status": "review"}):
                with self.assertRaises(SystemExit) as ctx:
                    tx_client.main()
                self.assertEqual(ctx.exception.code, 0)
                mocked_obtain.assert_not_called()

    def test_runs_with_simulated_api_key_flow(self):
        argv = ["send_10_transactions.py", "--api-url", "https://demo-api.example.com",
                "--api-key", "demo-key", "--count", "1"]
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.argv", argv):
            with mock.patch.object(tx_client, "obtain_token", return_value="obtained-token") as mocked_obtain, \
                 mock.patch.object(tx_client, "submit_transaction", return_value={"http_status": 200, "status": "review"}) as mocked_submit:
                with self.assertRaises(SystemExit) as ctx:
                    tx_client.main()
                self.assertEqual(ctx.exception.code, 0)
                mocked_obtain.assert_called_once()
                mocked_submit.assert_called_once()

    def test_rejects_when_no_credentials_present(self):
        argv = ["send_10_transactions.py", "--api-url", "https://demo-api.example.com"]
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.argv", argv):
            with self.assertRaises(SystemExit) as ctx:
                tx_client.main()
            self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
