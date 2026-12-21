"""Part B task 1: customer segments with K-Means."""
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DIR
from src.features import ORDERS_FEATURES

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
ORDERS_MODEL = os.path.join(PROCESSED_DIR, "orders_model.csv")
CUSTOMER_SEGMENTS = os.path.join(PROCESSED_DIR, "customer_segments.csv")
SEGMENTER = os.path.join("models", "segmenter.pkl")
CHOSEN_K = 3


def customer_table(features):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    return features.groupby("customer_id", as_index=False)[SEG_COLS].first()


def scan_k(cust, ks=range(2, 7)):
    """Standardise and fit K-Means for each K; return a table of inertia and silhouette."""
    X = StandardScaler().fit_transform(cust[SEG_COLS])
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": round(km.inertia_, 2),
                     "silhouette": round(silhouette_score(X, km.labels_), 4)})
    return pd.DataFrame(rows)


def fit_segmenter(cust, k=CHOSEN_K):
    """Fit the scaler and final K-Means; return (scaler, kmeans, labels)."""
    scaler = StandardScaler().fit(cust[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaler.transform(cust[SEG_COLS]))
    return scaler, km, km.labels_


def name_segments(profile):
    """Give each segment a business name from its profile (rule based on the means)."""
    names = {}
    freq = profile["orders_last_90d"].idxmax()
    names[freq] = "Loyal frequent diners"
    rest = profile.drop(index=freq)
    prem = rest["avg_order_value_inr"].idxmax()
    names[prem] = "Premium occasional spenders"
    for s in profile.index:
        if s not in names:
            names[s] = "New low-frequency users" if profile.loc[s, "customer_tenure_days"] < 200 else f"Segment {s}"
    return names


def assign_segment(row, bundle=None):
    """Assign a segment to one customer from its three columns using the saved segmenter."""
    bundle = bundle or joblib.load(SEGMENTER)
    x = pd.DataFrame([{c: row[c] for c in SEG_COLS}])
    return int(bundle["kmeans"].predict(bundle["scaler"].transform(x))[0])


def run():
    feats = pd.read_csv(ORDERS_FEATURES)
    cust = customer_table(feats)
    scan = scan_k(cust)
    scaler, km, labels = fit_segmenter(cust)
    cust["segment"] = labels
    feats = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       **{f"mean_{c}": (c, "mean") for c in SEG_COLS})
    prof["order_refund_rate_pct"] = feats.groupby("segment")["refund_requested"].mean() * 100
    prof["orders"] = feats.groupby("segment").size()
    names = name_segments(prof.rename(columns={f"mean_{c}": c for c in SEG_COLS}))
    prof["name"] = [names[s] for s in prof.index]
    feats.to_csv(ORDERS_MODEL, index=False)
    cust[["customer_id", "segment"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "names": names}, SEGMENTER)
    return scan, prof.round(2), cust


if __name__ == "__main__":
    scan, prof, cust = run()
    print("customers", len(cust))
    print(scan.to_markdown(index=False))
    print(prof.to_markdown())
