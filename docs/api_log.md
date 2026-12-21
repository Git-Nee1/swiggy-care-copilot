# API log (Part F)

Server started locally with:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Requests sent by `python -m src.api_demo` with httpx; times are wall-clock milliseconds measured by the client for that one request (localhost, laptop-class CPU, warm server).

## GET /health

```json
{
 "status": "ok",
 "model_version": "v2",
 "risk_threshold": 0.2
}
```

## POST /predict-risk

**Request** (valid) - HTTP 200, **45.2 ms**
```json
{
 "order_id": "ORD000266",
 "customer_id": "C0861",
 "order_date": "2026-05-08",
 "order_hour": 22,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "North Indian",
 "membership_level": "Gold",
 "payment_mode": "UPI",
 "weather": "Clear",
 "items_count": 2,
 "order_value_inr": 406,
 "delivery_distance_km": 2.5,
 "promised_eta_min": 30,
 "actual_delivery_min": 134,
 "restaurant_rating": 3.7,
 "customer_age": 35.0,
 "customer_tenure_days": 899,
 "orders_last_90d": 15,
 "avg_order_value_inr": 338,
 "is_high_value_order": false
}
```
**Response**
```json
{
 "order_id": "ORD000266",
 "risk_probability": 0.879645,
 "risk_threshold": 0.2,
 "is_high_risk": true,
 "model_version": "v2"
}
```

**Request** (valid) - HTTP 200, **22.6 ms**
```json
{
 "order_id": "ORD000002",
 "customer_id": "C0973",
 "order_date": "2026-06-02",
 "order_hour": 16,
 "city": "Hyderabad",
 "city_tier": "Metro",
 "cuisine_category": "Fast Food",
 "membership_level": "Silver",
 "payment_mode": "UPI",
 "weather": "Rain",
 "items_count": 6,
 "order_value_inr": 688,
 "delivery_distance_km": 3.5,
 "promised_eta_min": 29,
 "actual_delivery_min": 37,
 "restaurant_rating": 3.2,
 "customer_age": 26.0,
 "customer_tenure_days": 347,
 "orders_last_90d": 8,
 "avg_order_value_inr": 811,
 "is_high_value_order": false
}
```
**Response**
```json
{
 "order_id": "ORD000002",
 "risk_probability": 0.055022,
 "risk_threshold": 0.2,
 "is_high_risk": false,
 "model_version": "v2"
}
```

**Request** (invalid) - HTTP 422, **2.5 ms**
```json
{
 "order_id": "ORD26",
 "order_date": "2026-05-08",
 "order_hour": 22,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "North Indian",
 "membership_level": "Gold",
 "payment_mode": "Bitcoin",
 "weather": "Clear",
 "items_count": 2,
 "order_value_inr": 406,
 "delivery_distance_km": 2.5,
 "promised_eta_min": 30,
 "actual_delivery_min": 134,
 "restaurant_rating": 3.7,
 "customer_age": 35.0,
 "customer_tenure_days": 899,
 "orders_last_90d": 15,
 "avg_order_value_inr": 338,
 "is_high_value_order": false
}
```
**Response**
```json
{
 "detail": [
  {
   "type": "string_pattern_mismatch",
   "loc": [
    "body",
    "order_id"
   ],
   "msg": "String should match pattern '^ORD\\d{6}$'",
   "input": "ORD26",
   "ctx": {
    "pattern": "^ORD\\d{6}$"
   }
  },
  {
   "type": "missing",
   "loc": [
    "body",
    "customer_id"
   ],
   "msg": "Field required",
   "input": {
    "order_id": "ORD26",
    "order_date": "2026-05-08",
    "order_hour": 22,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "North Indian",
    "membership_level": "Gold",
    "payment_mode": "Bitcoin",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 406,
    "delivery_distance_km": 2.5,
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "restaurant_rating": 3.7,
    "customer_age": 35.0,
    "customer_tenure_days": 899,
    "orders_last_90d": 15,
    "avg_order_value_inr": 338,
    "is_high_value_order": false
   }
  },
  {
   "type": "literal_error",
   "loc": [
    "body",
    "payment_mode"
   ],
   "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
   "input": "Bitcoin",
   "ctx": {
    "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
   }
  }
 ]
}
```

## POST /triage

**Request** (valid) - HTTP 200, **21.2 ms**
```json
{
 "text": "the rider keeps circling and my order has not arrived yet"
}
```
**Response**
```json
{
 "category": "late_delivery",
 "confidence": 0.9963
}
```

**Request** (valid) - HTTP 200, **18.3 ms**
```json
{
 "text": "money got debited twice but the app says payment pending"
}
```
**Response**
```json
{
 "category": "payment_failure",
 "confidence": 0.9819
}
```

**Request** (invalid) - HTTP 422, **1.9 ms**
```json
{
 "text": ""
}
```
**Response**
```json
{
 "detail": [
  {
   "type": "string_too_short",
   "loc": [
    "body",
    "text"
   ],
   "msg": "String should have at least 1 character",
   "input": "",
   "ctx": {
    "min_length": 1
   }
  }
 ]
}
```

## POST /ask

**Request** (valid) - HTTP 200, **76.1 ms**
```json
{
 "message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.",
 "session_id": "demo-1"
}
```
**Response**
```json
{
 "session_id": "demo-1",
 "answer": "Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01]",
 "rule": "R3",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "The message names order ORD000266 (category late_delivery); look it up first, then check P01 compensation and refund risk.",
   "action": "get_order_details",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "Order found with delay 104 min; apply P01 thresholds (30 and 60 minutes).",
   "action": "check_delay_compensation",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "Score the refund risk so a high-risk order can be reviewed by a person (P12).",
   "action": "predict_refund_risk",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.8796,
    "threshold": 0.2,
    "is_high_risk": true
   }
  },
  {
   "thought": "Compose the answer from the first context chunk with mock_llm.",
   "action": "mock_llm",
   "action_input": "prompt with 3 context chunks",
   "observation": "Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01]"
  }
 ]
}
```

**Request** (valid) - HTTP 200, **84.2 ms**
```json
{
 "message": "Will I get any compensation for it?",
 "session_id": "demo-1"
}
```
**Response**
```json
{
 "session_id": "demo-1",
 "answer": "Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01]",
 "rule": "R4",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "No order ID here, but the customer asks about lateness/compensation and memory holds order ORD000266; use it.",
   "action": "get_order_details",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "Order found with delay 104 min; apply P01 thresholds (30 and 60 minutes).",
   "action": "check_delay_compensation",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "Score the refund risk so a high-risk order can be reviewed by a person (P12).",
   "action": "predict_refund_risk",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.8796,
    "threshold": 0.2,
    "is_high_risk": true
   }
  },
  {
   "thought": "Compose the answer from the first context chunk with mock_llm.",
   "action": "mock_llm",
   "action_input": "prompt with 4 context chunks",
   "observation": "Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01]"
  }
 ]
}
```

**Request** (valid) - HTTP 200, **48.9 ms**
```json
{
 "message": "How long does a card refund take?",
 "session_id": "demo-2"
}
```
**Response**
```json
{
 "session_id": "demo-2",
 "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]",
 "rule": "R8",
 "tools_called": [
  "search_policy"
 ],
 "trace": [
  {
   "thought": "A policy question (category refund_status); search the policy handbook.",
   "action": "search_policy",
   "action_input": "How long does a card refund take?",
   "observation": {
    "query": "How long does a card refund take?",
    "results": [
     {
      "policy_id": "P02",
      "score": 0.668
     },
     {
      "policy_id": "P05",
      "score": 0.3242
     },
     {
      "policy_id": "P01",
      "score": 0.3027
     }
    ]
   }
  },
  {
   "thought": "Compose the answer from the first context chunk with mock_llm.",
   "action": "mock_llm",
   "action_input": "prompt with 3 context chunks",
   "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]"
  }
 ]
}
```

**Request** (invalid) - HTTP 422, **2.0 ms**
```json
{
 "message": "Where is ORD00026?"
}
```
**Response**
```json
{
 "detail": [
  {
   "type": "missing",
   "loc": [
    "body",
    "session_id"
   ],
   "msg": "Field required",
   "input": {
    "message": "Where is ORD00026?"
   }
  }
 ]
}
```

## Batch versus real-time prediction (`src/predict.py`)

| mode | call | orders | total time | time per order |
|---|---|---|---|---|
| real-time | 100 x `predict_one(order_dict)` | 100 | 2190.5 ms (average 21.91 ms per call) | 21.905 ms |
| batch | 1 x `predict_batch('data/processed/orders_clean.csv', ...)` | 4000 | 105.6 ms | 0.026 ms |

Batch is about 830 times cheaper per order because the features, the segment lookup and the forest are run once over a whole matrix instead of once per order.

Agreement check on 20 orders (every 200th): largest |predict_one - predict_batch| = **0.00e+00** (asserted below 1e-9, compared in memory). The written CSV re-read matches to 0.0e+00.

**Which mode for which use case.** Batch suits the nightly or hourly list of orders that care should check
proactively before customers complain (score all of the day's delivered orders, flag those at or above
RISK_THRESHOLD and send the list to a human team), and refreshing dashboards. Real-time suits anything with a
customer waiting: the `/ask` chat agent scoring the order a customer is writing about, or `/predict-risk`
called when a ticket is opened, where one answer in tens of milliseconds matters more than throughput.

