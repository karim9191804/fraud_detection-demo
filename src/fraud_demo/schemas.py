"""Pydantic request/response models for the standalone demo API.

These schemas are designed specifically for this public demo. They are not
copied from, and do not mirror field-for-field, the private production API
contract.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DemoTransactionRequest(BaseModel):
    """A fully synthetic transaction submitted to the standalone demo API."""

    transaction_id: str = Field(..., examples=["DEMO-TX-0001"])
    amount: float = Field(..., gt=0, examples=[1250.0])
    currency: str = Field(default="USD", min_length=3, max_length=3)
    source_account: str = Field(..., examples=["DEMO-SRC-001"])
    destination_account: str = Field(..., examples=["DEMO-DST-001"])
    is_new_device: bool = Field(default=False)
    country_source: str = Field(default="XA", min_length=2, max_length=2)
    country_destination: str = Field(default="XA", min_length=2, max_length=2)
    account_tx_count_last_hour: int = Field(default=1, ge=0)
    counterparty_fanout_count: int = Field(default=1, ge=0)


class DemoPredictionResponse(BaseModel):
    transaction_id: str
    risk_score: float
    decision: Literal["ALLOW", "REVIEW", "BLOCK"]
    reasons: list[str]
    demo_mode: Literal[True] = True
    disclaimer: str


class DemoInfoResponse(BaseModel):
    name: str
    version: str
    demo_mode: Literal[True] = True
    disclaimer: str
    decisions: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    demo_mode: Literal[True] = True
