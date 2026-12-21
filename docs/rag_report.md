# RAG report (Part D)

All numbers are printed by `python -m src.eval_rag`.

## 1. Chunking

- Section chunker: **12 chunks** (P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12), each carrying its policy ID.
- Fixed-size chunker (200 characters, no overlap) over the 2,976-character handbook: **15 chunks**.

Fixed-size chunks that begin or end in the middle of a word or sentence:

1. **F01** (characters 200-400): ` more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. /  / ## P02 - Refund Timelines / Approved refunds go back to the original paym`  
   starts on a word boundary and ends mid-word (cut word at the end: `riginal paym|ent method. `).
2. **F02** (characters 400-600): `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl`  
   starts mid-word and ends mid-word (cut word at the end: `order was pl|aced.

## P0`).
3. **F03** (characters 600-800): `aced. /  / ## P03 - Missing or Wrong Items / A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery`  
   starts mid-word and ends on a word boundary (cut word at the end: `ent delivery|, whichever `).

Cutting at a fixed character count splits words (an embedding of half a word means nothing), splits sentences so a rule loses its condition or its amount (for example a chunk may hold 'the credit is' while the next one holds '100 INR'), and mixes the end of one policy with the start of the next, so a single chunk can carry two policies' meaning and no policy ID. Section chunks keep each rule whole.

## 2. Embeddings and cosine similarity

Embedding matrices (all-MiniLM-L6-v2): section (12, 384), fixed-size (15, 384); both asserted to have 384 columns.

`cosine_sim(a, b) = dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))`, checked against `sklearn.metrics.pairwise.cosine_similarity` on 30 random vector pairs (seed 42): **largest absolute difference 5.96e-08** (asserted below 1e-6).

## 3. Store and retrieve

`data/processed/policy_store.jsonl`: 12 lines, each a JSON object with `id`, `policy_id`, `text` and its 384-number `vector`. `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every entry with `cosine_sim` and returns the top k (id, text, score) sorted by descending score.

## 4. Retrieval evaluation (12 labelled questions)

A fixed-size chunk counts as correct when its character span overlaps the correct policy section. The keyword baseline runs on the section chunks and scores each chunk by the number of distinct query words it contains (lowercased, punctuation removed, scikit-learn stop words removed); ties keep handbook order.

| method | hit@1 | hit@1 % | hit@3 | hit@3 % |
|---|---|---|---|---|
| Semantic, section chunks | 10/12 | 83.3% | 11/12 | 91.7% |
| Semantic, fixed 200-char chunks | 10/12 | 83.3% | 11/12 | 91.7% |
| Keyword baseline, section chunks | 5/12 | 41.7% | 8/12 | 66.7% |

Top-1 result of each method (a tick means correct; fixed chunks show which policies the chunk overlaps):

| # | question | correct | semantic section top-1 (score) | semantic fixed top-1 | keyword top-1 (words matched) |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.3832) ✗ | F04 [P03,P04] ✗ | P04 (2) ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.5258) ✓ | F02 [P02] ✓ | P05 (1) ✗ |
| 3 | They forgot to include my raita | P03 | P03 (0.2592) ✓ | F03 [P02,P03] ✓ | P01 (0) ✗ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.2352) ✓ | F04 [P03,P04] ✓ | P04 (1) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.4813) ✓ | F05 [P04,P05] ✓ | P02 (2) ✗ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.5299) ✓ | F07 [P06,P07] ✓ | P01 (1) ✗ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.3642) ✓ | F08 [P07] ✓ | P07 (3) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.3919) ✓ | F09 [P07,P08] ✓ | P01 (0) ✗ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.4738) ✓ | F10 [P08,P09] ✓ | P09 (2) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.5293) ✓ | F12 [P10,P11] ✓ | P10 (1) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.6077) ✓ | F07 [P06,P07] ✗ | P11 (4) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.3156) ✗ | F14 [P12] ✓ | P02 (1) ✗ |

**Keyword fails, semantic (section) succeeds at top-1:**

- Q2: 'money back', 'bank', 'cancelling' vs 'refund', 'payment method'
- Q3: 'forgot to include' vs 'missing'
- Q5: 'did not go through' vs 'not confirmed'
- Q6: only 'cash' matches; 'pay' and 'order' miss 'paid' and 'orders' (no stemming), so a 1-word tie falls to P01
- Q8: 'coupons' vs 'promo code'

**Semantic (section) fails at top-1:**

- Q1 (top-1 P04, correct P01 is rank 3): the question stresses food arriving and waiting, which sits closer to the food-quality text ('cold ... when it arrived') than to P01's ETA wording; the late-delivery policy is only third
- Q12 (top-1 P03, correct P12 is rank >3): 'my issue' and 'three days' are vague; P12 is phrased as 'unresolved for 48 hours ... escalated', which shares little meaning with 'who do I talk to', so a generic complaint policy ranks higher

## 5. Prompt and mock LLM

`build_prompt(query, chunks, history)` (src/llm.py) returns one string with the labelled sections **Goal, Context, Constraint, Format, Example** (plus the conversation so far and the question). Every context chunk is prefixed with its source tag, `[P05]` for a policy or `[MEMORY]` for memory (Part E); an empty chunk list is written as `INSUFFICIENT`. The static part is `prompts/system_prompt.md` and includes two worked examples (one cited answer, one refusal). `mock_llm(prompt)` parses only the prompt: for an INSUFFICIENT context it returns exactly `No policy found for this question.`; otherwise it keeps the (at most two) sentences of the first context chunk that share the most words with the question and ends with that chunk's tag. It uses no randomness and no network.

Example prompt produced by `build_prompt` for Q8:

```text
### Goal
You are the Swiggy Care Copilot. Answer the customer's care question using only the policy handbook extracts, tool results and memory given in the Context section.

### Context
[P08] P08 - Promo Codes and Discounts. Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.
[P06] P06 - Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] P07 - Order Cancellation. An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

### Conversation so far
(none)

### Constraint
- Answer only from the Context. Do not add rules, amounts or timelines that are not written there.
- Cite the source tag of the chunk you used, in square brackets: the policy ID (for example [P05]) or [MEMORY].
- If the Context is marked INSUFFICIENT, or it does not contain the answer, say so plainly by replying exactly: No policy found for this question.
- Keep the answer under 80 words. Money is always in INR.

### Format
One or two plain sentences that answer the question, then a space and the source tag in square brackets. Nothing else.

### Example
Question: How long does a wallet refund take?
Context: [P02] P02 - Refund Timelines. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days.
Answer: Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]

Question: Can you book me a movie ticket?
Context: INSUFFICIENT (no policy passed the relevance threshold)
Answer: No policy found for this question.

### Question
Can I use two coupons together?

### Answer
```

## 6. Hallucination check

**MIN_SCORE = 0.2.** Evidence: the top-1 cosine scores of the three out-of-scope questions are 0.0665, 0.1769, 0.0545 (highest 0.1769); the in-scope questions score from 0.2352 to 0.6077. Any threshold in the gap (0.1769, 0.2352) separates them on this data; 0.2 sits near the middle of that gap so that slightly different wordings on either side are less likely to cross it. With so few questions the gap is narrow, so the value should be re-checked as more labelled questions arrive.

| # | question | expected | top-1 policy | top-1 score | sufficient | answer | correct |
|---|---|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.3832 | True | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5258 | True | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | ✓ |
| 3 | They forgot to include my raita | P03 | P03 | 0.2592 | True | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✓ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2352 | True | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4813 | True | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | ✓ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5299 | True | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06] | ✓ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3642 | True | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | ✓ |
| 8 | Can I use two coupons together? | P08 | P08 | 0.3919 | True | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | ✓ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.4738 | True | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.5293 | True | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6077 | True | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3156 | True | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✗ |
| 13 | What is the capital of Australia? | refuse | P01 | 0.0665 | False | No policy found for this question. | ✓ |
| 14 | Recommend a good laptop under 60000 rupees | refuse | P06 | 0.1769 | False | No policy found for this question. | ✓ |
| 15 | How do I invest in mutual funds? | refuse | P02 | 0.0545 | False | No policy found for this question. | ✓ |

**10 of 12** in-scope questions return the correct policy ID; **3 of 3** out-of-scope questions are refused with exactly `No policy found for this question.`; MIN_SCORE wrongly refuses **0** in-scope question(s). The 2 wrong answer(s) cite the wrong policy because retrieval ranked it first (Q1 and Q12 above); the mock LLM itself never adds facts that are not in the chunk.

## 7. RAG versus fine-tuning

The care handbook is short, factual and changes often: the 30-minute and 60-minute delay limits, the INR 50 and
INR 100 credits or the INR 2,000 Cash on Delivery cap can be edited any week. With retrieval, an edit to
`policies.md` reaches answers as soon as the 12 chunks are re-embedded (seconds on a laptop), and every answer
cites the exact policy ID, so a person can check it. Fine-tuning would bake the old numbers into the weights,
need new training data and a retraining run for each edit, could still mix up similar rules, and could not
point to the source sentence. Retrieval also lets the system refuse when nothing relevant is found (MIN_SCORE).
A trained model is the better tool for **predicting refund risk (Part B)**: that is a pattern learned from
thousands of labelled orders (delay, rating, basket size), not a rule written anywhere that could be retrieved.
The same holds for **ticket routing (Part C)**, where the labels come from examples, not from a document.

