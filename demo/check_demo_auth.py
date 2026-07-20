"""
demo/check_demo_auth.py -- Verify that authentication against an authorized
demo API deployment succeeds, without ever exposing the resulting token.

This is a reference client only. It requires a deployment you have been
authorized to use -- there is no public API endpoint included in this
repository.

Configuration (in order of priority):
    1. Command-line arguments (--api-url / --api-key)
    2. Environment variables (FRAUD_DEMO_API_URL / FRAUD_DEMO_API_KEY)
    3. Neither provided -> the script exits with a clear error message.

Usage:
    python demo/check_demo_auth.py --api-url https://demo-api.example.com --api-key <key>
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import NoReturn

try:
    import requests
except ImportError:
    print("ERROR: 'requests' is not installed. Run: pip install -r requirements-demo.txt")
    sys.exit(1)

DEFAULT_TIMEOUT_SECONDS = 15.0


def fail(message: str) -> NoReturn:
    print(f"ERROR: {message}")
    sys.exit(1)


def normalize_api_url(url: str) -> str:
    return url.rstrip("/")


def check_health(api_url: str, timeout: float) -> None:
    try:
        resp = requests.get(f"{api_url}/health", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        print(f"Health check: {data.get('status', 'unknown')}")
    except requests.exceptions.RequestException as exc:
        print(f"Health check failed (non-fatal): {exc}")


def request_demo_token(api_url: str, api_key: str, timeout: float) -> dict:
    """Exchange an API key for a token and return the raw response body.

    The caller is responsible for never printing or persisting the token --
    this function only validates that a well-formed response was received.
    """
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
        data = resp.json()
    except ValueError:
        fail("The /auth/token response was not valid JSON.")

    if "access_token" not in data or not data["access_token"]:
        fail("The /auth/token response did not include a valid access_token field.")

    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify that authentication against an authorized demo API "
            "deployment succeeds, without exposing the resulting token."
        )
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("FRAUD_DEMO_API_URL"),
        help="Base URL of the demo API deployment (or set FRAUD_DEMO_API_URL).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("FRAUD_DEMO_API_KEY"),
        help="API key for the demo deployment (or set FRAUD_DEMO_API_KEY).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("FRAUD_DEMO_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
        help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.api_url:
        fail("No demo API URL provided. Use --api-url or set FRAUD_DEMO_API_URL.")
    if not args.api_key:
        fail("No API key provided. Use --api-key or set FRAUD_DEMO_API_KEY.")

    api_url = normalize_api_url(args.api_url)

    check_health(api_url, args.timeout)
    request_demo_token(api_url, args.api_key, args.timeout)

    print("Authentication check completed successfully.")


if __name__ == "__main__":
    main()
