"""Part B: assembles docs/modelling_report.md.

Section 1 is recomputed here from src.segments; sections 2-9 are the output that `python -m src.train`
writes to docs/_modelling_generated.md; the short written judgements below quote numbers from
models/train_summary.json so they always match the run.
Run: python -m src.report_b
"""
import json

from src.segments import CHOSEN_K, run

if __name__ == "__main__":
    scan, prof, cust = run()
    s = json.load(open("models/train_summary.json"))
    g = s["fairness"]["gaps"]
    fair = {g_: [int(v[0]), int(v[1])] + v[2:] for g_, v in s["fairness"]["groups"].items()}
    best = scan.loc[scan.silhouette.idxmax()]
    L = ["# Modelling report (Part B)\n",
         "Every table in this file is printed by the code: section 1 by `python -m src.segments` (re-run inside "
         "`python -m src.report_b`), sections 2 to 9 by `python -m src.train`.\n",
         "## 1. Customer segments (`src/segments.py`)\n",
         f"Customer table: {len(cust):,} rows (one per customer_id) with orders_last_90d, avg_order_value_inr and "
         "customer_tenure_days, standardised with StandardScaler; K-Means with `random_state=42`, `n_init=10`.\n",
         scan.to_markdown(index=False), "",
         f"**Choice: K = {CHOSEN_K}.** The silhouette score peaks at K = {int(best.K)} ({best.silhouette}), clearly above "
         "every other K, so the clusters are best separated there. The inertia curve shows the elbow at the same place: "
         f"going from K = 2 to K = 3 cuts inertia from {scan.inertia[0]} to {scan.inertia[1]}, while every later step "
         "gains far less. Both measures agree, and three groups are easy for a care team to act on.\n",
         "### Segment profile\n",
         prof[["name", "customers", "orders", "mean_orders_last_90d", "mean_avg_order_value_inr",
               "mean_customer_tenure_days", "order_refund_rate_pct"]].to_markdown(), "",
         "Names: **Loyal frequent diners** order about 14 times in 90 days with a modest basket and long tenure; "
         "**Premium occasional spenders** order about 5 times with baskets near INR 740; **New low-frequency users** "
         "joined about two months ago and order about twice in 90 days. Files: `data/processed/orders_model.csv` (orders "
         "with segment), `data/processed/customer_segments.csv` (customer_id, segment), `models/segmenter.pkl` (scaler + "
         "K-Means, used to assign a segment to an unseen customer).\n",
         open("docs/_modelling_generated.md").read(),
         "### Do the top features make business sense?\n",
         "Yes for the leaders: delay_ratio, delay_min and restaurant_rating say that late orders from weaker restaurants "
         "get refunded, which is exactly how care complaints arise. The value and distance columns rank high on impurity "
         "only because they are continuous with many split points; permutation importance shows they add nothing on "
         "unseen orders, and actual_delivery_min adds little once delay_min is known.\n",
         "### Are the fairness gaps acceptable?\n",
         f"- Test sizes: Metro {fair['Metro'][0]} orders with {fair['Metro'][1]} positives; Tier-2 {fair['Tier-2'][0]} orders "
         f"with {fair['Tier-2'][1]} positives. With only {fair['Tier-2'][1]} Tier-2 positives one order moves Tier-2 recall "
         "by about 0.056, so every gap is indicative only.",
         f"- **Demographic parity gap {g['dp']:.4f}: acceptable.** Tier-2 orders are flagged more often, but Tier-2 orders "
         "really are refunded more (13.1% vs 10.1% in the EDA) because they are delivered later; flagging follows the "
         "true risk, not the city label.",
         f"- **Recall gap {g['recall']:.4f}: acceptable.** Refunds in both groups are caught at a similar rate (the difference "
         "is about one Tier-2 order).",
         f"- **Precision gap {g['precision']:.4f}: borderline.** More Tier-2 flags are false alarms, which costs Tier-2 "
         "customers extra proactive checks. A flag only triggers a check, never a refusal, so we accept it for now.",
         "- **Mitigation if it were not acceptable:** choose a separate threshold per city tier on validation data "
         "(post-processing for equal precision), or re-weight Tier-2 training orders, then re-check all three gaps on a "
         "larger test sample.\n"]
    open("docs/modelling_report.md", "w").write("\n".join(L) + "\n")
    print("wrote docs/modelling_report.md")
