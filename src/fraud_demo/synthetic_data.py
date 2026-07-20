"""Fully synthetic example transactions for the standalone demo.

Every value produced here is generated from a fixed seed for
reproducibility. Nothing in this module is derived from, sampled from, or
otherwise related to any real dataset.
"""

from __future__ import annotations

import random

from .settings import DEMO_SEED

SCENARIOS = [
    "normal",
    "unusual_frequency",
    "new_device",
    "geo_inconsistency",
    "network_concentration",
]


def _rng_for(index: int) -> random.Random:
    return random.Random(DEMO_SEED + index)


def build_synthetic_transaction(scenario: str = "normal", index: int = 1) -> dict:
    """Build one fully synthetic transaction payload illustrating `scenario`.

    Deterministic for a given (scenario, index) pair thanks to the fixed
    demo seed.
    """
    rng = _rng_for(index)
    tx = {
        "transaction_id": f"DEMO-TX-{index:04d}",
        "amount": round(rng.uniform(50, 2000), 2),
        "currency": "USD",
        "source_account": f"DEMO-SRC-{index:03d}",
        "destination_account": f"DEMO-DST-{index:03d}",
        "is_new_device": False,
        "country_source": "XA",
        "country_destination": "XA",
        "account_tx_count_last_hour": 1,
        "counterparty_fanout_count": 1,
    }

    if scenario == "unusual_frequency":
        tx["account_tx_count_last_hour"] = rng.randint(15, 30)
    elif scenario == "new_device":
        tx["is_new_device"] = True
    elif scenario == "geo_inconsistency":
        tx["country_destination"] = "XB"
    elif scenario == "network_concentration":
        tx["counterparty_fanout_count"] = rng.randint(10, 20)
    elif scenario != "normal":
        raise ValueError(f"Unknown demo scenario: {scenario!r}")

    return tx


def sample_batch(count: int = 5) -> list[dict]:
    """Return one synthetic transaction per known scenario, cycling if
    count exceeds the number of scenarios."""
    return [
        build_synthetic_transaction(SCENARIOS[i % len(SCENARIOS)], index=i + 1)
        for i in range(count)
    ]
