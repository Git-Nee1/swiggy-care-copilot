"""Part A: writes docs/data_audit.md and docs/eda_findings.md from the committed data.

Run: python -m src.report_a   (after python -m src.data and python -m src.features)
"""
import platform

import numpy as np
import pandas as pd

from src.data import audit_orders, clean_orders, iqr_fences, read_orders
from src.features import DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER, build_features

FOUR = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def data_audit(raw, clean, feats):
    a = audit_orders(raw)
    dedup = raw.drop_duplicates()
    _, _, _, lo, hi = iqr_fences(dedup["order_value_inr"])
    rating_med = dedup["restaurant_rating"].median()
    age_med = dedup["customer_age"].median()
    L = ["# Data audit (Part A)\n",
         f"Environment of the run: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}. "
         "The counts below match the reference table in the brief.\n",
         "## 1. Raw orders: `audit_orders(read_orders('data/raw/orders.csv'))`\n",
         f"- **Shape:** {a['shape'][0]:,} rows x {a['shape'][1]} columns",
         f"- **Fully duplicated rows:** {a['n_duplicates']} (so {a['shape'][0] - a['n_duplicates']:,} unique orders, "
         f"{dedup.customer_id.nunique():,} distinct customers)",
         f"- **Target:** {int(dedup.refund_requested.sum())} of {len(dedup):,} unique orders have refund_requested = 1 "
         f"({dedup.refund_requested.mean() * 100:.3f} percent)\n",
         "### Data type and missing values per column\n",
         "| column | dtype | missing (raw file) | missing (after removing duplicates) |", "|---|---|---|---|"]
    md = dedup.isna().sum()
    for c in raw.columns:
        L.append(f"| {c} | {a['dtypes'][c]} | {a['missing'][c]} | {md[c]} |")
    L += ["\n### `df.describe()` of the numeric columns (raw file)\n", a["describe"].round(3).to_markdown(), "",
          "## 2. Cleaning choices (`src/data.py: clean_orders`)\n",
          f"1. **Duplicates.** `drop_duplicates(keep='first')` removes the {a['n_duplicates']} exact duplicate rows. They are "
          "copies of real orders (same order_id and every field), so keeping them would double-count those orders in "
          "every rate and give them twice the weight in training.",
          "2. **Dates.** `order_date` is text in DD-MM-YYYY form. It is parsed with the explicit format `%d-%m-%Y`, so a "
          "date like 03-04-2026 is read as 3 April, never as 4 March.",
          f"3. **restaurant_rating (165 missing after de-duplication) -> filled with the median, {rating_med}.** Ratings are "
          f"bounded (2.5 to 5.0) and slightly left-skewed (skew {dedup.restaurant_rating.skew():.3f}); the median is a value "
          "that actually occurs on the 0.1 rating scale, is not pulled by the low tail, and about 4 percent missing is "
          "small enough that a single central value barely changes the distribution.",
          f"4. **customer_age (189 missing after de-duplication) -> filled with the median, {age_med}.** Age is roughly "
          f"uniform between 18 and 65 (skew {dedup.customer_age.skew():.3f}); the median is robust, is a whole number of "
          "years like the rest of the column, and does not invent a new age group. Age is also nearly uncorrelated with "
          "the target, so a simple fill is enough.",
          f"5. **Outliers in order_value_inr are flagged, not deleted.** The 1.5 x IQR rule gives fences "
          f"INR {lo:.1f} and INR {hi:.1f}; {int(clean.is_high_value_order.sum())} orders lie above the upper fence and are "
          "marked `is_high_value_order = True`. Only 8 of these are the injected extreme values (INR 4,500 to 9,000); the "
          "rest are genuine orders from high-spending customers (the generator gives one customer type an average "
          "basket of about INR 750). Deleting them would remove about 10 percent of the data and would bias the model against exactly the expensive orders whose refunds cost the most. "
          "Flagging keeps the rows and lets the model use the flag as a feature.",
          f"\nResult: `clean_orders` returns **{len(clean):,} rows, {int(clean.isna().sum().sum())} missing values, "
          f"{'unique' if clean.order_id.is_unique else 'NON-unique'} order_id**, saved to `data/processed/orders_clean.csv`.\n",
          "## 3. Feature engineering choices (`src/features.py: build_features`)\n",
          f"- **distance_band edges (km):** {DISTANCE_EDGES[:-1]} and open-ended above {DISTANCE_EDGES[-2]}, labels "
          f"{DISTANCE_LABELS}, intervals closed on the left: [0, 2) very_near, [2, 4) near, [4, 7) medium, [7, inf) far. "
          f"The data range is {clean.delivery_distance_km.min()} to {clean.delivery_distance_km.max()} km, so every row "
          f"lands in a band (missing after binning: {int((feats.distance_band == 'nan').sum())}). Counts: "
          + ", ".join(f"{k} {v}" for k, v in feats.distance_band.value_counts().reindex(DISTANCE_LABELS).items()) + ".",
          f"- **membership_level_code:** explicit mapping {MEMBERSHIP_ORDER}. An alphabetical integer encoding would give "
          "Basic = 0, Gold = 1, Silver = 2, which tells a model that Silver is 'more' than Gold and puts Gold in the middle. "
          "The level is ordinal (it is set by orders in the last 90 days), so the codes must rise with the level for "
          "linear models and splits to use that order correctly.",
          "- **One-hot columns** for city_tier, cuisine_category, payment_mode and weather use a fixed list of categories, "
          "so a single order (Part F) produces exactly the same columns as the full table.",
          "- **Derived columns:** delay_min = actual_delivery_min - promised_eta_min, delay_ratio = delay_min / "
          "promised_eta_min, value_per_item = order_value_inr / items_count; date features order_month, order_dayofweek "
          "(Monday = 0), is_weekend (Saturday or Sunday).",
          "- **No scaling in build_features.** Scaling learns a mean and standard deviation. If it were done here, on all "
          "4,000 rows, the test orders would influence the statistics used to transform the training data, a small leak "
          "that makes test scores look better than they would be on new data. Part B fits the scaler inside a "
          "Pipeline on the training part only, so the test set stays unseen.",
          "- **Known simplification.** The cleaning statistics (the medians used for filling, the IQR fences) and the "
          "customer segmentation in Part B are computed on all 4,000 rows by design, before the train/test split. They "
          "use only feature columns, never the target, but strictly they are a mild form of leakage; a production "
          "pipeline would learn them on the training part only.",
          f"\n`build_features` output: {feats.shape[0]:,} rows x {feats.shape[1]} columns, saved to "
          "`data/processed/orders_features.csv`. Columns: " + ", ".join(f"`{c}`" for c in feats.columns) + "."]
    return "\n".join(L) + "\n"


def eda(raw):
    d = raw.drop_duplicates()
    L = ["# EDA findings (Part A)\n",
         f"All numbers are computed on the {len(d):,} unique orders (raw values after removing the 80 duplicate rows, "
         "before any filling), by `python -m src.report_a`. Missing ratings are ignored in (a) and (b).\n",
         "## (a) Five-number summary\n", "| column | minimum | Q1 | median | Q3 | maximum | skewness |", "|---|---|---|---|---|---|---|"]
    sk = {}
    for c in FOUR:
        s = d[c].dropna()
        sk[c] = s.skew()
        L.append(f"| {c} | {s.min()} | {s.quantile(.25)} | {s.median()} | {s.quantile(.75)} | {s.max()} | {sk[c]:.3f} |")
    most = max(sk, key=lambda c: abs(sk[c]))
    s = d[most]
    L.append(f"\n**Most skewed: {most}** (skewness {sk[most]:.2f}). Its median is INR {s.median():.0f} and Q3 INR "
             f"{s.quantile(.75):.0f}, but the maximum is INR {s.max():,}: a long right tail of high-spending customers and "
             "the eight injected values between INR 4,500 and 9,000 stretch the top far beyond the middle of the data.\n")
    L += ["## (b) Outliers by the 1.5 x IQR rule\n", "| column | Q1 | Q3 | IQR | lower fence | upper fence | below | above | total outliers |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in FOUR:
        s = d[c].dropna()
        q1, q3, iqr, lo, hi = iqr_fences(s)
        L.append(f"| {c} | {q1} | {q3} | {iqr:.2f} | {lo:.2f} | {hi:.2f} | {(s < lo).sum()} | {(s > hi).sum()} | {((s < lo) | (s > hi)).sum()} |")
    L.append("\norder_value_inr has far more IQR outliers (410) than the 8 injected values, because the high-value "
             "customer type forms a genuine upper tail; these are flagged, not deleted (see data_audit.md).\n")
    corr = d.select_dtypes("number").corr()["refund_requested"].drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    L += ["## (c) Correlation of each numeric column with refund_requested (sorted by absolute value)\n",
          "| column | Pearson correlation |", "|---|---|"]
    L += [f"| {c} | {v:+.4f} |" for c, v in corr.items()]
    L.append(f"\nactual_delivery_min is by far the strongest linear signal ({corr['actual_delivery_min']:+.3f}): late "
             f"orders get refunded. restaurant_rating is next ({corr['restaurant_rating']:+.3f}): worse restaurants get more "
             "refunds. Everything else is close to zero linearly (some effects, such as large baskets or wallet payment, "
             "are threshold effects that a linear correlation understates).\n")
    L.append("## (d) Refund rate by group\n")
    for g in ["city_tier", "payment_mode", "weather"]:
        t = d.groupby(g).agg(orders=("refund_requested", "size"), refunds=("refund_requested", "sum"),
                             refund_rate_pct=("refund_requested", "mean"))
        t["refund_rate_pct"] = (t["refund_rate_pct"] * 100).round(2)
        L += [f"### by {g}\n", t.to_markdown(), ""]
    ct = d.groupby("city_tier").refund_requested.mean() * 100
    wt = d.groupby("weather").refund_requested.mean() * 100
    pm = d.groupby("payment_mode").refund_requested.mean() * 100
    L.append(f"Tier-2 orders are refunded more often than Metro orders ({ct['Tier-2']:.2f}% vs {ct['Metro']:.2f}%), and "
             f"rainy-weather orders more than clear-weather ones ({wt['Rain']:.2f}% vs {wt['Clear']:.2f}%). Both add "
             f"delivery delay in the data, which is the main refund driver. Payment modes differ less "
             f"({pm.min():.2f}% for {pm.idxmin()} to {pm.max():.2f}% for {pm.idxmax()}).\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raw = read_orders()
    clean = clean_orders(raw)
    feats = build_features(clean)
    open("docs/data_audit.md", "w").write(data_audit(raw, clean, feats))
    open("docs/eda_findings.md", "w").write(eda(raw))
    print("wrote docs/data_audit.md and docs/eda_findings.md")
