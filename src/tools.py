"""Part E: the four agent tools. Each returns a dictionary and never raises on bad input."""
import re

import pandas as pd

from src.data import ORDERS_CLEAN, load_clean_orders
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_cache = {}


def _orders():
    if "orders" not in _cache:
        _cache["orders"] = load_clean_orders(ORDERS_CLEAN).set_index("order_id", drop=False)
    return _cache["orders"]


def _row(order_id):
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    df = _orders()
    if order_id not in df.index:
        return None, {"error": f"order {order_id} not found"}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} if the ID is malformed (not ORD + six digits) or not found.
    """
    r, err = _row(order_id)
    if err:
        return err
    return {"order_id": r.order_id, "city": r.city, "payment_mode": r.payment_mode,
            "promised_eta_min": int(r.promised_eta_min), "actual_delivery_min": int(r.actual_delivery_min),
            "delay_min": int(r.actual_delivery_min - r.promised_eta_min), "order_value_inr": int(r.order_value_inr),
            "membership_level": r.membership_level}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions and score it with models/model_v2.pkl.

    Returns order_id, risk_probability, threshold and is_high_risk (probability >= RISK_THRESHOLD), or {"error": ...}.
    """
    r, err = _row(order_id)
    if err:
        return err
    order = r.drop(labels=["refund_requested"]).to_dict()
    p = predict_one(order)
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Retrieve the top-3 policy sections for a question (Part D retrieval). Returns {"query", "results"}."""
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": h["id"], "score": round(h["score"], 4), "text": h["text"]}
                                        for h in hits]}
