"""Part F: sends real requests to the running API, times predict_one vs predict_batch, writes docs/api_log.md.

1) start the server:   uvicorn app:app --host 127.0.0.1 --port 8000
2) in another shell:   python -m src.api_demo
"""
import json
import time

import httpx
import numpy as np

from src.data import ORDERS_CLEAN, load_clean_orders
from src.predict import predict_batch, predict_one

BASE = "http://127.0.0.1:8000"
START_CMD = "uvicorn app:app --host 127.0.0.1 --port 8000"


def order_payload(row):
    d = row.drop(labels=["refund_requested"]).to_dict()
    d["order_date"] = row.order_date.strftime("%Y-%m-%d")
    for k, v in d.items():
        if hasattr(v, "item"):
            d[k] = v.item()
    return d


def main():
    orders = load_clean_orders()
    by_id = orders.set_index("order_id", drop=False)
    good1 = order_payload(by_id.loc["ORD000266"])
    good2 = order_payload(by_id.loc["ORD000002"])
    bad = dict(good1, order_id="ORD26", payment_mode="Bitcoin")
    del bad["customer_id"]
    calls = [
        ("POST", "/predict-risk", good1), ("POST", "/predict-risk", good2), ("POST", "/predict-risk", bad),
        ("POST", "/triage", {"text": "the rider keeps circling and my order has not arrived yet"}),
        ("POST", "/triage", {"text": "money got debited twice but the app says payment pending"}),
        ("POST", "/triage", {"text": ""}),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "Will I get any compensation for it?", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo-2"}),
        ("POST", "/ask", {"message": "Where is ORD00026?"}),
    ]
    md = ["# API log (Part F)\n", f"Server started locally with:\n\n```bash\n{START_CMD}\n```\n",
          "Requests sent by `python -m src.api_demo` with httpx; times are wall-clock milliseconds measured by the client "
          "for that one request (localhost, laptop-class CPU, warm server).\n"]
    with httpx.Client(base_url=BASE, timeout=60) as c:
        h = c.get("/health")
        md += ["## GET /health\n", "```json", json.dumps(h.json(), indent=1), "```\n"]
        current = None
        for method, path, body in calls:
            if path != current:
                md.append(f"## POST {path}\n")
                current = path
            t0 = time.perf_counter()
            r = c.post(path, json=body)
            ms = (time.perf_counter() - t0) * 1000
            resp = r.json()
            if path == "/ask" and "trace" in resp:
                resp["trace"] = [{k: (v if k != "observation" or not isinstance(v, dict) or "results" not in v
                                      else {"query": v["query"], "results": [{"policy_id": x["policy_id"], "score": x["score"]}
                                                                             for x in v["results"]]})
                                  for k, v in t.items()} for t in resp["trace"]]
            md += [f"**Request** ({'invalid' if r.status_code >= 400 else 'valid'}) - HTTP {r.status_code}, **{ms:.1f} ms**",
                   "```json", json.dumps(body, indent=1), "```", "**Response**", "```json",
                   json.dumps(resp, indent=1, default=str), "```\n"]

    # ---- batch vs real-time
    rows = [order_payload(orders.iloc[i]) for i in range(100)]
    predict_one(rows[0])  # warm-up (loads the model and segment table)
    t0 = time.perf_counter()
    singles = [predict_one(r) for r in rows]
    one_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = predict_batch(ORDERS_CLEAN, "data/processed/batch_predictions.csv")
    batch_total = time.perf_counter() - t0
    idx = list(range(0, 4000, 200))
    agree = max(abs(predict_one(order_payload(orders.iloc[i])) - batch[i]) for i in idx)
    assert agree < 1e-9
    import pandas as pd
    written = pd.read_csv("data/processed/batch_predictions.csv")
    csv_diff = float(np.max(np.abs(written.refund_risk.values - batch)))
    md += ["## Batch versus real-time prediction (`src/predict.py`)\n",
           "| mode | call | orders | total time | time per order |", "|---|---|---|---|---|",
           f"| real-time | 100 x `predict_one(order_dict)` | 100 | {one_total * 1000:.1f} ms (average {one_total * 10:.2f} ms per call) | {one_total * 10:.3f} ms |",
           f"| batch | 1 x `predict_batch('data/processed/orders_clean.csv', ...)` | {len(batch)} | {batch_total * 1000:.1f} ms | {batch_total * 1000 / len(batch):.3f} ms |",
           f"\nBatch is about {one_total / 100 / (batch_total / len(batch)):.0f} times cheaper per order because the "
           "features, the segment lookup and the forest are run once over a whole matrix instead of once per order.\n",
           f"Agreement check on 20 orders (every 200th): largest |predict_one - predict_batch| = **{agree:.2e}** "
           f"(asserted below 1e-9, compared in memory). The written CSV re-read matches to {csv_diff:.1e}.\n",
           "**Which mode for which use case.** Batch suits the nightly or hourly list of orders that care should check",
           "proactively before customers complain (score all of the day's delivered orders, flag those at or above",
           "RISK_THRESHOLD and send the list to a human team), and refreshing dashboards. Real-time suits anything with a",
           "customer waiting: the `/ask` chat agent scoring the order a customer is writing about, or `/predict-risk`",
           "called when a ticket is opened, where one answer in tens of milliseconds matters more than throughput.\n"]
    open("docs/api_log.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[-12:]))


if __name__ == "__main__":
    main()
