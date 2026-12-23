# Agent report (Part E)

All transcripts and tables are printed by `python -m src.run_agent_report`.

## 1. Tools (`src/tools.py`)

| tool | returns | on bad input |
|---|---|---|
| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level | `{"error": ...}` if not ORD + six digits, or not found |
| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr (P01: >= 60 min INR 100, >= 30 min INR 50, else INR 0), policy_id | the same error dict |
| `predict_refund_risk(order_id)` | order_id, risk_probability (models/model_v2.pkl via Part A features), threshold, is_high_risk | the same error dict |
| `search_policy(query)` | query, top-3 results (policy_id, score, text) from Part D retrieval | never fails |

## 2. Agent loop and rule table (`src/agent.py`)

`run_agent(message, session)` runs **Perceive** (raw text, any `ORD...` token by regex, ticket category from `classify_ticket`), **Reason** (validation first, then the rule table, with a Thought string), **Act** (calls the chosen tools) and **Observe** (tool results, key facts, the buffer view and recalled turns go into `build_prompt`, and `mock_llm` writes the answer). Every trace entry has the keys `thought`, `action`, `action_input`, `observation`.

| rule | condition (checked in this order) | tools | first context chunk |
|---|---|---|---|
| R1 | empty or whitespace-only message | none, polite refusal | - |
| R2 | an `ORD...` token that is not ORD + exactly six digits | none, polite refusal | - |
| R3 | a well-formed order ID in the message, whatever the class | get_order_details; if error -> polite refusal and nothing else; else check_delay_compensation, predict_refund_risk | [P01] delay and INR amount |
| R5 | memory question about name / which order (`remind me which order`, `what is my name`, ...) | none (key facts) | [MEMORY] key facts |
| R6 | memory question about an earlier question (`what did I ask`, `earlier about`) | none (vector recall) | [MEMORY] recalled turn |
| R4 | no ID, message about lateness or compensation (waiting or credit alone counts only if no other topic, such as a refund, is named), and memory has a last order ID | as R3, on the remembered order | [P01] delay and INR amount |
| R7 | introduction only (the whole message is `I am <Name>`, optionally `from <City>`) | none | [MEMORY] greeting from key facts |
| R8 | anything else: a policy question (the class label only decides this path) | search_policy | top policy if score >= MIN_SCORE (0.20), else `No policy found for this question.` |

After the main chunks, every prompt also carries the key facts and the two most similar recalled turns as [MEMORY] chunks, and the buffer view (at most 150 approximate tokens) as the conversation so far.

## 3. Validation behaviour

**Message:** `'Where is ORD00026?'`  
Rule R2; tools called: none  
**Answer:** I'm sorry, ORD00026 is not a valid order ID. Order IDs look like ORD followed by six digits, for example ORD000266. Could you check and send it again?  
Trace:
```json
[
 {
  "thought": "ORD00026 is not ORD followed by exactly six digits; refuse before calling any tool.",
  "action": "refuse",
  "action_input": "Where is ORD00026?",
  "observation": "I'm sorry, ORD00026 is not a valid order ID. Order IDs look like ORD followed by six digits, for example ORD000266. Could you check and send it again?"
 }
]
```

**Message:** `'   '`  
Rule R1; tools called: none  
**Answer:** I'm sorry, your message looks empty. Could you tell me what went wrong with your order?  
Trace:
```json
[
 {
  "thought": "The message is empty, so there is nothing to act on; refuse politely without tools.",
  "action": "refuse",
  "action_input": "   ",
  "observation": "I'm sorry, your message looks empty. Could you tell me what went wrong with your order?"
 }
]
```

**Message:** `'ORD999999 never reached me'`  
Rule R3; tools called: ['get_order_details']  
**Answer:** I'm sorry, I could not find order ORD999999 in our records. Please check the order ID, and I'll be glad to help once I can see the order.  
Trace:
```json
[
 {
  "thought": "The message names order ORD999999 (category late_delivery); look it up first, then check P01 compensation and refund risk.",
  "action": "get_order_details",
  "action_input": "ORD999999",
  "observation": {
   "error": "order ORD999999 not found"
  }
 },
 {
  "thought": "The message names order ORD999999 (category late_delivery); look it up first, then check P01 compensation and refund risk.",
  "action": "refuse",
  "action_input": "ORD999999 never reached me",
  "observation": "I'm sorry, I could not find order ORD999999 in our records. Please check the order ID, and I'll be glad to help once I can see the order."
 }
]
```

## 4. Memory (`src/memory.py`)

`Memory` keeps a **conversation buffer** (every turn, role user/AI), **key facts** (name from `I am` / `My name is`, city from `from`, the last order ID; every read uses `.get()` with a default) and **vector memory** (each user turn embedded with all-MiniLM-L6-v2 with its turn number; `recall(query, k=2)` returns the most similar past turns). `MAX_CONTEXT_TOKENS = 150` (tokens = whitespace-separated words); `history_for_prompt()` returns the most recent turns that fit, dropping older ones from the view only.

## 5. Scripted 12-turn session (one session)

| turn | user | answer | rule | tools called | buffer view tokens | turns dropped from view | recalled turns (turn: score) | memory component |
|---|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav, noted that you are from Pune. How can I help you with your order today? [MEMORY] | R7 | none | 24 | 0 (no) | - | key facts |
| 2 | My order ORD000266 was very late. | Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01] | R3 | get_order_details, check_delay_compensation, predict_refund_risk | 62 | 0 (no) | 1: 0.1524 | tools (order table) |
| 3 | Will I get any compensation for it? | Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01] | R4 | get_order_details, check_delay_compensation, predict_refund_risk | 101 | 0 (no) | 2: 0.1132; 1: 0.0451 | key facts (last_order_id) + tools |
| 4 | Also what is the refund timeline for UPI? | Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | R8 | search_policy | 145 | 0 (no) | 2: 0.2707; 3: 0.2178 | policy retrieval |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | R8 | search_policy | 148 | 2 (yes) | 2: 0.2399; 3: 0.1533 | policy retrieval |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | R8 | search_policy | 145 | 5 (yes) | 5: 0.2203; 2: 0.1347 | policy retrieval |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | R8 | search_policy | 143 | 7 (yes) | 2: 0.1921; 3: 0.1879 | policy retrieval |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | R8 | search_policy | 148 | 8 (yes) | 2: 0.1882; 7: 0.1296 | policy retrieval |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | R8 | search_policy | 121 | 12 (yes) | 4: 0.3241; 7: 0.3065 | policy retrieval |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06] | R8 | search_policy | 146 | 13 (yes) | 7: 0.42; 9: 0.2303 | policy retrieval |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav and the order you complained about is ORD000266. [MEMORY] | R5 | none | 139 | 14 (yes) | 2: 0.4922; 3: 0.188 | key facts |
| 12 | What did I ask earlier about changing my number? | In turn 6 you asked: "How do I change my registered mobile number?" (recalled from vector memory, similarity 0.5552). [MEMORY] | R6 | none | 127 | 16 (yes) | 6: 0.5552; 11: 0.3059 | vector memory recall |

- **Turn 3** has no order ID. Rule R4 took `last_order_id = ORD000266` from the **key facts** and called the tools: the answer states a delay of 104 minutes and INR 100.
- **Turn 11** is answered from the **key facts** (name Aarav, order ORD000266) while 14 older buffer entries (user and AI messages), including user turns 1 and 2 where those facts were said, are already dropped from the buffer view.
- **Turn 12** is answered from **vector memory**: recall returned turn 6 ("How do I change my registered mobile number?") with cosine similarity 0.5552.
- The buffer view never exceeds 150 tokens (asserted in the code); older turns are first dropped at user turn 5.

Full trace of turn 3:

```json
[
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
  "action_input": "prompt with 5 context chunks",
  "observation": "Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01]"
 }
]
```

## 6. Scenario evaluation (fresh session each)

| # | message | tools called | delay (min) | compensation (INR) | answer | expected | match |
|---|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 | 100 | Order ORD000266 was delivered 104 minutes after the promised ETA (promised 30, actual 134 minutes). Under policy P01 the compensation is INR 100, added to the wallet automatically within 24 hours. [P01] | {"delay": 104, "inr": 100, "policy": "P01"} | ✓ |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58 | 50 | Order ORD000047 was delivered 58 minutes after the promised ETA (promised 41, actual 99 minutes). Under policy P01 the compensation is INR 50, added to the wallet automatically within 24 hours. [P01] | {"delay": 58, "inr": 50, "policy": "P01"} | ✓ |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | Order ORD000009 was delivered 30 minutes after the promised ETA (promised 37, actual 67 minutes). Under policy P01 the compensation is INR 50, added to the wallet automatically within 24 hours. [P01] | {"delay": 30, "inr": 50, "policy": "P01"} | ✓ |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | 0 | Order ORD000001 was delivered 29 minutes after the promised ETA (promised 31, actual 60 minutes). Under policy P01 the compensation is INR 0, because the delay is under 30 minutes. [P01] | {"delay": 29, "inr": 0} | ✓ |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | Order ORD000002 was delivered 8 minutes after the promised ETA (promised 29, actual 37 minutes). Under policy P01 the compensation is INR 0, because the delay is under 30 minutes. [P01] | {"delay": 8, "inr": 0} | ✓ |
| 6 | ORD999999 never reached me | get_order_details | - | - | I'm sorry, I could not find order ORD999999 in our records. Please check the order ID, and I'll be glad to help once I can see the order. | {"only": ["get_order_details"]} | ✓ |
| 7 | Where is ORD00026? | none | - | - | I'm sorry, ORD00026 is not a valid order ID. Order IDs look like ORD followed by six digits, for example ORD000266. Could you check and send it again? | {"only": []} | ✓ |
| 8 | How long does a card refund take? | search_policy | - | - | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | {"only": ["search_policy"], "cite": "P02"} | ✓ |

**8 of 8 scenarios match the expected result.**

## 7. Single agent or several

I built one agent because every request here is short and touches a small, fixed set of four cheap tools; a
single rule table keeps the behaviour predictable and testable (each scenario maps to exactly one rule), and
one memory object is shared without any hand-off. Splitting would add routing overhead and more places for
facts to get lost, with no gain at this size. I would split it when the tools or volume grow: for example a
**Triage agent** (classifies the ticket and validates IDs, hands over category, order ID and key facts), an
**Order agent** (order lookup, P01 compensation and refund risk, hands over the computed amounts and risk flag)
and a **Policy agent** (retrieval and grounded answers, hands back the cited answer), plus a human-review step
for orders flagged high risk (P12). That makes sense once each part needs its own model, permissions (the order
agent touches payments) or scaling, or when different teams own them.

