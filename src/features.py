"""Part A: feature engineering on the cleaned orders."""
import os

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, load_clean_orders

ORDERS_FEATURES = os.path.join(PROCESSED_DIR, "orders_features.csv")

# Manually chosen distance bands (km). Data range is 0.4 to 14.0 km; edges cover 0 to infinity.
DISTANCE_EDGES = [0, 2, 4, 7, np.inf]
DISTANCE_LABELS = ["very_near", "near", "medium", "far"]

# Ordinal mapping that keeps Basic < Silver < Gold.
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Build the model feature table from cleaned orders (no scaling here).

    Fixed category lists are used for the one-hot columns, so a single order produces the
    same columns as the full table (needed by predict_one in Part F).
    """
    d = df.copy()
    d["order_date"] = pd.to_datetime(d["order_date"])
    f = pd.DataFrame({"order_id": d["order_id"], "customer_id": d["customer_id"]})
    f["order_month"] = d["order_date"].dt.month
    f["order_dayofweek"] = d["order_date"].dt.day_of_week
    f["is_weekend"] = (f["order_dayofweek"] >= 5).astype(int)
    for c in ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
              "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
              "orders_last_90d", "avg_order_value_inr"]:
        f[c] = d[c]
    f["is_high_value_order"] = d["is_high_value_order"].astype(int)
    f["delay_min"] = d["actual_delivery_min"] - d["promised_eta_min"]
    f["delay_ratio"] = f["delay_min"] / d["promised_eta_min"]
    f["value_per_item"] = d["order_value_inr"] / d["items_count"]
    f["distance_band"] = pd.cut(d["delivery_distance_km"], bins=DISTANCE_EDGES,
                                labels=DISTANCE_LABELS, right=False).astype(str)
    f["membership_level_code"] = d["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    for col, cats in NOMINAL.items():
        for cat in cats:
            f[f"{col}_{cat.replace(' ', '_')}"] = (d[col] == cat).astype(int)
    if "refund_requested" in d:
        f["refund_requested"] = d["refund_requested"]
    return f


if __name__ == "__main__":
    feats = build_features(load_clean_orders())
    feats.to_csv(ORDERS_FEATURES, index=False)
    print("orders_features", feats.shape, "distance_band missing", int(feats.distance_band.isna().sum()))
    print(feats.distance_band.value_counts().to_string())


DISTANCE_CODE = {lab: i for i, lab in enumerate(DISTANCE_LABELS)}
ID_COLS = ["order_id", "customer_id"]
TARGET = "refund_requested"


def to_model_matrix(df, n_segments=3):
    """Turn a feature table that has a segment column into the numeric model matrix X.

    distance_band becomes an ordinal code (the bands are ordered) and segment is one-hot encoded
    with a fixed set of columns, so one row and the full table give identical columns.
    """
    X = df.drop(columns=[c for c in ID_COLS + [TARGET] if c in df.columns]).copy()
    X["distance_band"] = X["distance_band"].map(DISTANCE_CODE).astype(int)
    seg = X.pop("segment").astype(int)
    for s in range(n_segments):
        X[f"segment_{s}"] = (seg == s).astype(int)
    return X.astype(float)
