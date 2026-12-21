"""Part A: reading, auditing and cleaning the raw order and ticket data."""
import os

import pandas as pd

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
ORDERS_RAW = os.path.join(RAW_DIR, "orders.csv")
TICKETS_RAW = os.path.join(RAW_DIR, "tickets.csv")
ORDERS_CLEAN = os.path.join(PROCESSED_DIR, "orders_clean.csv")

DATE_FORMAT = "%d-%m-%Y"


def read_orders(path=ORDERS_RAW):
    """Read the orders CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path=TICKETS_RAW):
    """Read the tickets CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a dict with the shape, dtypes, missing counts, duplicate count and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Return (q1, q3, iqr, lower_fence, upper_fence) for a numeric Series by the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Clean the raw orders.

    1. drop exact duplicate rows (keep first);
    2. parse order_date with the explicit format DD-MM-YYYY;
    3. fill missing restaurant_rating with its median and missing customer_age with its median;
    4. flag order_value_inr outliers (1.5 x IQR rule) in is_high_value_order instead of deleting them.
    Returns 4,000 rows with no missing values and unique order_id.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    out["restaurant_rating"] = out["restaurant_rating"].fillna(out["restaurant_rating"].median())
    out["customer_age"] = out["customer_age"].fillna(out["customer_age"].median())
    _, _, _, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    assert out["order_id"].is_unique
    assert out.isna().sum().sum() == 0
    return out


def load_clean_orders(path=ORDERS_CLEAN):
    """Read data/processed/orders_clean.csv with order_date parsed as datetime."""
    return pd.read_csv(path, parse_dates=["order_date"])


if __name__ == "__main__":
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    clean = clean_orders(read_orders())
    clean.to_csv(ORDERS_CLEAN, index=False)
    print("orders_clean", clean.shape, "missing", int(clean.isna().sum().sum()),
          "high-value flagged", int(clean.is_high_value_order.sum()))
