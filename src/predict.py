"""Parts B and F: load the refund-risk models and predict one order or a whole file."""
import os

import joblib
import numpy as np
import pandas as pd

from src.features import build_features, to_model_matrix
from src.segments import CHOSEN_K, CUSTOMER_SEGMENTS, SEGMENTER

# Cheapest threshold in the Part B task 6 cost table (written by src/train.py).
RISK_THRESHOLD = 0.2
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
DEFAULT_VERSION = "v2"

_cache = {}


def load_model(version=DEFAULT_VERSION):
    """Load models/model_<version>.pkl ("v1" = untuned baseline, "v2" = champion)."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    if version not in _cache:
        model = joblib.load(MODEL_FILES[version])
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1  # one thread: avoids per-call thread start-up for single orders; same predictions
        _cache[version] = model
    return _cache[version]


def _segments():
    if "segments" not in _cache:
        _cache["segments"] = pd.read_csv(CUSTOMER_SEGMENTS).set_index("customer_id")["segment"].to_dict()
        _cache["segmenter"] = joblib.load(SEGMENTER)
    return _cache["segments"], _cache["segmenter"]


def _matrix(clean_df, model):
    """Cleaned orders -> features (Part A) -> segment lookup -> model matrix in the model's column order."""
    feats = build_features(clean_df)
    seg_map, segmenter = _segments()
    seg = feats["customer_id"].map(seg_map)
    if seg.isna().any():  # unseen customer: assign with the saved scaler + K-Means
        cols = segmenter["columns"]
        miss = seg.isna()
        seg[miss] = segmenter["kmeans"].predict(segmenter["scaler"].transform(feats.loc[miss, cols]))
    feats["segment"] = seg.astype(int)
    X = to_model_matrix(feats, CHOSEN_K)
    return X[list(model.feature_names_in_)]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Real-time mode: one cleaned order (all cleaned columns except refund_requested) -> risk probability."""
    model = load_model(version)
    df = pd.DataFrame([order_dict])
    return float(model.predict_proba(_matrix(df, model))[:, 1][0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Batch mode: score every order in a cleaned-orders CSV, write order_id, probability and flag.

    Returns the probabilities as a NumPy array (computed in memory before the CSV is written).
    """
    model = load_model(version)
    df = pd.read_csv(input_csv, parse_dates=["order_date"])
    df = df.drop(columns=["refund_requested"], errors="ignore")
    proba = model.predict_proba(_matrix(df, model))[:, 1]
    out = pd.DataFrame({"order_id": df["order_id"], "refund_risk": proba, "is_risky": proba >= RISK_THRESHOLD})
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        out.to_csv(output_csv, index=False)
    return np.asarray(proba)
