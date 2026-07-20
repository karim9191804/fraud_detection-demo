"""
demo/send_10_transactions.py -- Submit a configurable number of synthetic
transactions to an authorized demo API deployment and print a filtered
summary of the results.

This is a reference client only. It requires a deployment you have been
authorized to use -- there is no public API endpoint included in this
repository. All transaction data generated here is synthetic.

Configuration (in order of priority):
    1. Command-line arguments
    2. Environment variables (FRAUD_DEMO_API_URL / FRAUD_DEMO_API_KEY /
       FRAUD_DEMO_TOKEN / FRAUD_DEMO_TIMEOUT_SECONDS)
    3. Neither provided -> the script exits with a clear error message.

Usage:
    python demo/send_10_transactions.py --api-url https://demo-api.example.com --api-key <key>
    python demo/send_10_transactions.py --api-url https://demo-api.example.com --token <token> --count 5
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from typing import NoReturn, Optional

try:
    import requests
except ImportError:
    print("ERROR: 'requests' is not installed. Run: pip install -r requirements-demo.txt")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except ImportError:
    pass

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_COUNT = 10
MAX_COUNT = 50
DEFAULT_DELAY_SECONDS = 0.3


def fail(message: str) -> NoReturn:
    print(f"ERROR: {message}")
    sys.exit(1)


def normalize_api_url(url: str) -> str:
    return url.rstrip("/")


def build_synthetic_transaction(index: int) -> dict:
    """Build a fully synthetic, minimal transaction payload for demo purposes."""
    amount = round(100.0 + ((index * 137) % 5000), 2)
    return {
        "transaction_id": f"DEMO-TX-{index:04d}",
        "source_account": f"DEMO-SOURCE-{index:03d}",
        "destination_account": f"DEMO-DEST-{index:03d}",
        "amount": amount,
        "currency": "TND",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def obtain_token(api_url: str, api_key: str, timeout: float) -> str:
    try:
        resp = requests.post(
            f"{api_url}/auth/token",
            json={"api_key": api_key},
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        fail(f"Could not reach {api_url}/auth/token ({exc})")

    if resp.status_code == 401:
        fail("Authentication failed: the provided API key was rejected.")
    if not resp.ok:
        fail(f"Unexpected response from /auth/token: HTTP {resp.status_code}")

    try:
        return resp.json()["access_token"]
    except (ValueError, KeyError):
        fail("The /auth/token response did not include an access_token field.")


def filter_public_response(status_code: int, body: Optional[dict]) -> dict:
    """Keep only fields safe for public display -- never internal scoring detail."""
    if not isinstance(body, dict):
        return {
            "http_status": status_code,
            "message": "Transaction processed, but the response format was not recognized by the public client.",
        }

    filtered: dict = {"http_status": status_code}
    for key in ("transaction_id", "status", "decision", "message"):
        if key in body:
            filtered[key] = body[key]

    if len(filtered) == 1:
        filtered["message"] = (
            "Transaction processed, but the response format was not recognized by the public client."
        )

    return filtered


def submit_transaction(api_url: str, token: str, timeout: float, tx: dict) -> dict:
    try:
        resp = requests.post(
            f"{api_url}/transactions",
            headers={"Authorization": f"Bearer {token}"},
            json=tx,
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        return {"http_status": 0, "message": f"Network error: {exc}"}

    try:
        body = resp.json()
    except ValueError:
        body = None

    return filter_public_response(resp.status_code, body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit synthetic transactions to an authorized demo API deployment."
    )
    parser.add_argument("--api-url", default=os.getenv("FRAUD_DEMO_API_URL"),
                         help="Base URL of the demo API deployment (or set FRAUD_DEMO_API_URL).")
    parser.add_argument("--api-key", default=os.getenv("FRAUD_DEMO_API_KEY"),
                         help="API key used to obtain a token, if --token is not provided (or set FRAUD_DEMO_API_KEY).")
    parser.add_argument("--token", default=os.getenv("FRAUD_DEMO_TOKEN"),
                         help="Reuse an existing bearer token instead of authenticating (or set FRAUD_DEMO_TOKEN).")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                         help=f"Number of synthetic transactions to send (1-{MAX_COUNT}, default: {DEFAULT_COUNT}).")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_SECONDS,
                         help=f"Delay in seconds between requests (default: {DEFAULT_DELAY_SECONDS}).")
    parser.add_argument("--timeout", type=float,
                         default=float(os.getenv("FRAUD_DEMO_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
                         help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.api_url:
        fail("No demo API URL provided. Use --api-url or set FRAUD_DEMO_API_URL.")
    if not (1 <= args.count <= MAX_COUNT):
        fail(f"--count must be between 1 and {MAX_COUNT}.")

    api_url = normalize_api_url(args.api_url)

    if args.token:
        token = args.token
    elif args.api_key:
        token = obtain_token(api_url, args.api_key, args.timeout)
    else:
        fail(
            "No credentials provided. Use --token/FRAUD_DEMO_TOKEN to reuse an "
            "existing token, or --api-key/FRAUD_DEMO_API_KEY to obtain one."
        )

    print(f"Submitting {args.count} synthetic transaction(s) to the configured demo deployment...\n")

    successes = 0
    failures = 0

    for i in range(1, args.count + 1):
        tx = build_synthetic_transaction(i)
        result = submit_transaction(api_url, token, args.timeout, tx)

        ok = 200 <= result.get("http_status", 0) < 300
        successes += int(ok)
        failures += int(not ok)

        label = "OK  " if ok else "FAIL"
        print(f"  [{label}] {tx['transaction_id']} -> {result}")

        if i < args.count:
            time.sleep(args.delay)

    print(f"\nSummary: {successes} succeeded, {failures} failed, {args.count} total.")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
