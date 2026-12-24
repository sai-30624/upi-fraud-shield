"""UPI Fraud Shield REST API.

    uvicorn api.main:app --reload
    open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from upi_shield.scorer import FraudShield  # noqa: E402

MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_shield.joblib")
HISTORY_PATH = os.getenv("HISTORY_PATH", "data/transactions.csv")
shield: FraudShield | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global shield
    shield = FraudShield(MODEL_PATH)
    if os.path.exists(HISTORY_PATH):
        shield.warm_up(pd.read_csv(HISTORY_PATH, parse_dates=["timestamp"]))
    yield


app = FastAPI(
    title="UPI Fraud Shield API",
    description="Real-time, explainable fraud detection for UPI payments with alerts in English, Hindi and Telugu.",
    version="1.0.0",
    lifespan=lifespan,
)


class Transaction(BaseModel):
    txn_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    sender: str = Field(..., examples=["user12@okaxis"])
    receiver: str = Field(..., examples=["refund.helpdesk@ybl"])
    receiver_type: Literal["person", "merchant"] = "person"
    amount: float = Field(..., gt=0, examples=[9999])
    txn_type: Literal["P2P", "P2M_QR", "COLLECT"] = "P2P"
    device_id: str = Field(..., examples=["dev12_0"])
    city: str = "unknown"
    lat: float = Field(..., examples=[16.307])
    lon: float = Field(..., examples=[80.436])
    pin_attempts: int = Field(0, ge=0)
    receiver_account_age_days: int = Field(365, ge=0)


class Reason(BaseModel):
    code: str
    impact: Optional[float]
    text: Optional[str] = None


class ScoreResponse(BaseModel):
    txn_id: Optional[str]
    decision: Literal["APPROVE", "STEP_UP", "BLOCK"]
    risk_score: int
    fraud_probability: float
    reasons: list[Reason]
    alert: dict[str, str]
    latency_ms: float


def _to_dict(t: Transaction) -> dict:
    d = t.model_dump()
    d["timestamp"] = d["timestamp"] or datetime.now()
    return d


@app.get("/health")
def health():
    return {"status": "ok", "model": shield.model_name, "customers_known": len(shield.state.senders)}


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction, commit: bool = True):
    """Score one payment. `commit=false` scores it without saving it to the customer's history."""
    return shield.score(_to_dict(txn), commit=commit)


@app.post("/score/batch", response_model=list[ScoreResponse])
def score_batch(txns: list[Transaction]):
    return [shield.score(_to_dict(t)) for t in txns]


@app.get("/stats")
def stats():
    return {**shield.stats, "thresholds": shield.thresholds}
