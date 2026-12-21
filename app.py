"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start: uvicorn app:app --host 127.0.0.1 --port 8000
"""
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

SESSIONS: dict[str, Memory] = {}


@asynccontextmanager
async def lifespan(_app):
    load_model(DEFAULT_VERSION)  # warm up the champion model, the ticket classifier and the embedder once
    classify_ticket("warm up")
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0", lifespan=lifespan)


class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (everything in orders_clean.csv except refund_requested)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    d = order.model_dump()
    d["order_date"] = str(d["order_date"])
    p = predict_one(d)
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    memory = SESSIONS.setdefault(req.session_id, Memory())
    out = run_agent(req.message, memory)
    return {"session_id": req.session_id, "answer": out["answer"], "rule": out["rule"],
            "tools_called": out["tools_called"], "trace": out["trace"]}
