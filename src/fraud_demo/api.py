"""Standalone FastAPI application for the public demo.

This app is entirely self-contained: it does not call out to, import from,
or depend on the private production implementation, its models, its
configuration, or any external service (Kafka, Redis, Ollama, Docker). It
requires no network access and no credentials to run.
"""

from __future__ import annotations

from fastapi import FastAPI

from .engine import DemoFraudEngine
from .schemas import (
    DemoInfoResponse,
    DemoPredictionResponse,
    DemoTransactionRequest,
    HealthResponse,
)
from .settings import API_TITLE, API_VERSION, DEMO_DISCLAIMER

app = FastAPI(title=API_TITLE, version=API_VERSION)
_engine = DemoFraudEngine()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/demo/info", response_model=DemoInfoResponse)
def demo_info() -> DemoInfoResponse:
    return DemoInfoResponse(
        name=API_TITLE,
        version=API_VERSION,
        disclaimer=DEMO_DISCLAIMER,
        decisions=["ALLOW", "REVIEW", "BLOCK"],
    )


@app.post("/predict", response_model=DemoPredictionResponse)
def predict(tx: DemoTransactionRequest) -> DemoPredictionResponse:
    risk_score, reasons = _engine.score(tx)
    decision = _engine.decide(risk_score)
    return DemoPredictionResponse(
        transaction_id=tx.transaction_id,
        risk_score=risk_score,
        decision=decision,
        reasons=reasons,
        disclaimer=DEMO_DISCLAIMER,
    )
