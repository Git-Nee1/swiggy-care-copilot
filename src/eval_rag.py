"""Part D: evaluates chunking, cosine similarity, retrieval and grounded answers; writes docs/rag_report.md.

Run: python -m src.eval_rag
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import MIN_SCORE, NO_POLICY, answer_details
from src.rag import (build_store, cosine_sim, embed_chunks, fixed_chunks, keyword_retrieve, load_policies,
                     load_store, retrieve, section_chunks)

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
# One-phrase explanations, written after reading the retrieval table below.
KEYWORD_GAPS = {
    1: "'reached after an hour' / 'wait' vs 'arrives 60 minutes after the promised ETA'",
    2: "'money back', 'bank', 'cancelling' vs 'refund', 'payment method'",
    3: "'forgot to include' vs 'missing'",
    4: "'stone cold', 'soggy' vs 'cold, stale'",
    5: "'did not go through' vs 'not confirmed'",
    6: "only 'cash' matches; 'pay' and 'order' miss 'paid' and 'orders' (no stemming), so a 1-word tie falls to P01",
    7: "'changed my mind', 'charge' vs 'cancelled', 'cancellation fee'",
    8: "'coupons' vs 'promo code'",
    9: "'new SIM', 'number' vs 'mobile number'",
    10: "'freezes' vs 'freezing'",
    11: "'pay delivery fee', 'small orders' vs 'free delivery on orders above 199 INR'",
    12: "'nobody solved', 'who do I talk to' vs 'unresolved', 'escalated'",
}
SEMANTIC_FAIL_REASONS = {
    1: "the question stresses food arriving and waiting, which sits closer to the food-quality text ('cold ... when it "
       "arrived') than to P01's ETA wording; the late-delivery policy is only third",
    12: "'my issue' and 'three days' are vague; P12 is phrased as 'unresolved for 48 hours ... escalated', which "
        "shares little meaning with 'who do I talk to', so a generic complaint policy ranks higher",
}


def overlaps(chunk, sec):
    return chunk["start"] < sec["end"] and sec["start"] < chunk["end"]


def main():
    text = load_policies()
    secs = section_chunks(text)
    fixed = fixed_chunks(text)
    sec_by_id = {s["id"]: s for s in secs}
    md = ["# RAG report (Part D)\n", "All numbers are printed by `python -m src.eval_rag`.\n", "## 1. Chunking\n",
          f"- Section chunker: **{len(secs)} chunks** ({', '.join(s['id'] for s in secs)}), each carrying its policy ID.",
          f"- Fixed-size chunker (200 characters, no overlap) over the {len(text):,}-character handbook: "
          f"**{len(fixed)} chunks**.\n", "Fixed-size chunks that begin or end in the middle of a word or sentence:\n"]
    shown = 0
    for c in fixed:
        s, e = c["start"], c["end"]
        mid_start = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        mid_end = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if (mid_start or mid_end) and shown < 3:
            shown += 1
            md.append(f"{shown}. **{c['id']}** (characters {s}-{e}): `{c['text'].replace(chr(10), ' / ')}`  ")
            md.append(f"   starts {'mid-word' if mid_start else 'on a word boundary'} and ends "
                      f"{'mid-word' if mid_end else 'on a word boundary'} (cut word at the end: "
                      f"`{text[max(s, e - 12):e]}|{text[e:e + 12]}`).")
    md.append("\nCutting at a fixed character count splits words (an embedding of half a word means nothing), splits "
              "sentences so a rule loses its condition or its amount (for example a chunk may hold 'the credit is' "
              "while the next one holds '100 INR'), and mixes the end of one policy with the start of the next, so a "
              "single chunk can carry two policies' meaning and no policy ID. Section chunks keep each rule whole.\n")

    Xs, Xf = embed_chunks(secs), embed_chunks(fixed)
    assert Xs.shape[1] == 384 and Xf.shape[1] == 384
    allv = np.vstack([Xs, Xf])
    rng = np.random.default_rng(42)
    pairs = [tuple(rng.choice(len(allv), 2, replace=False)) for _ in range(30)]
    diffs = [abs(cosine_sim(allv[i], allv[j]) - cosine_similarity(allv[i:i + 1], allv[j:j + 1])[0, 0]) for i, j in pairs]
    assert max(diffs) < 1e-6
    md += ["## 2. Embeddings and cosine similarity\n",
           f"Embedding matrices (all-MiniLM-L6-v2): section {Xs.shape}, fixed-size {Xf.shape}; both asserted to have "
           "384 columns.\n",
           "`cosine_sim(a, b) = dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))`, checked against "
           f"`sklearn.metrics.pairwise.cosine_similarity` on {len(pairs)} random vector pairs (seed 42): **largest "
           f"absolute difference {max(diffs):.2e}** (asserted below 1e-6).\n"]
    build_store()
    store = load_store()
    md += ["## 3. Store and retrieve\n",
           f"`data/processed/policy_store.jsonl`: {len(store)} lines, each a JSON object with `id`, `policy_id`, `text` "
           "and its 384-number `vector`. `retrieve(query, k=3, store=...)` embeds the query with the same model, scores "
           "every entry with `cosine_sim` and returns the top k (id, text, score) sorted by descending score.\n"]

    fixed_store = [{"id": c["id"], "text": c["text"], "vector": v.tolist()} for c, v in zip(fixed, Xf)]
    fixed_by_id = {c["id"]: c for c in fixed}
    rows, hits = [], {"sem_sec": [0, 0], "sem_fix": [0, 0], "kw": [0, 0]}
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        a = retrieve(q, 3, store)
        b = retrieve(q, 3, fixed_store)
        c = keyword_retrieve(q, secs, 3)
        ok_a = [r["id"] == gold for r in a]
        ok_b = [overlaps(fixed_by_id[r["id"]], sec_by_id[gold]) for r in b]
        ok_c = [r["id"] == gold for r in c]
        for key, ok in [("sem_sec", ok_a), ("sem_fix", ok_b), ("kw", ok_c)]:
            hits[key][0] += ok[0]
            hits[key][1] += any(ok)
        rows.append((n, q, gold, a, b, c, ok_a, ok_b, ok_c))
    md += ["## 4. Retrieval evaluation (12 labelled questions)\n",
           "A fixed-size chunk counts as correct when its character span overlaps the correct policy section. The "
           "keyword baseline runs on the section chunks and scores each chunk by the number of distinct query words it "
           "contains (lowercased, punctuation removed, scikit-learn stop words removed); ties keep handbook order.\n",
           "| method | hit@1 | hit@1 % | hit@3 | hit@3 % |", "|---|---|---|---|---|"]
    for key, name in [("sem_sec", "Semantic, section chunks"), ("sem_fix", "Semantic, fixed 200-char chunks"),
                      ("kw", "Keyword baseline, section chunks")]:
        h1, h3 = hits[key]
        md.append(f"| {name} | {h1}/12 | {100 * h1 / 12:.1f}% | {h3}/12 | {100 * h3 / 12:.1f}% |")
    md += ["\nTop-1 result of each method (a tick means correct; fixed chunks show which policies the chunk overlaps):\n",
           "| # | question | correct | semantic section top-1 (score) | semantic fixed top-1 | keyword top-1 (words matched) |",
           "|---|---|---|---|---|---|"]
    for n, q, gold, a, b, c, ok_a, ok_b, ok_c in rows:
        fc = fixed_by_id[b[0]["id"]]
        ov = ",".join(s["id"] for s in secs if overlaps(fc, s)) or "header"
        md.append(f"| {n} | {q} | {gold} | {a[0]['id']} ({a[0]['score']:.4f}) {'✓' if ok_a[0] else '✗'} | "
                  f"{b[0]['id']} [{ov}] {'✓' if ok_b[0] else '✗'} | {c[0]['id']} ({c[0]['score']}) {'✓' if ok_c[0] else '✗'} |")
    md.append("\n**Keyword fails, semantic (section) succeeds at top-1:**\n")
    for n, q, gold, a, b, c, ok_a, ok_b, ok_c in rows:
        if not ok_c[0] and ok_a[0]:
            md.append(f"- Q{n}: {KEYWORD_GAPS[n]}")
    md.append("\n**Semantic (section) fails at top-1:**\n")
    for n, q, gold, a, b, c, ok_a, ok_b, ok_c in rows:
        if not ok_a[0]:
            md.append(f"- Q{n} (top-1 {a[0]['id']}, correct {gold} is rank "
                      f"{[r['id'] for r in a].index(gold) + 1 if gold in [r['id'] for r in a] else '>3'}): "
                      f"{SEMANTIC_FAIL_REASONS.get(n, 'see table')}")

    # ---- 6. hallucination check
    md += ["\n## 5. Prompt and mock LLM\n",
           "`build_prompt(query, chunks, history)` (src/llm.py) returns one string with the labelled sections **Goal, "
           "Context, Constraint, Format, Example** (plus the conversation so far and the question). Every context chunk is "
           "prefixed with its source tag, `[P05]` for a policy or `[MEMORY]` for memory (Part E); an empty chunk list is "
           "written as `INSUFFICIENT`. The static part is `prompts/system_prompt.md` and includes two worked examples (one "
           "cited answer, one refusal). `mock_llm(prompt)` parses only the prompt: for an INSUFFICIENT context it returns "
           f"exactly `{NO_POLICY}`; otherwise it keeps the (at most two) sentences of the first context chunk that share "
           "the most words with the question and ends with that chunk's tag. It uses no randomness and no network.\n"]
    det = answer_details(QUESTIONS[7][0])
    from src.llm import mock_llm
    assert mock_llm(det["prompt"]) == mock_llm(det["prompt"])
    md += ["Example prompt produced by `build_prompt` for Q8:\n", "```text", det["prompt"].strip(), "```\n",
           "## 6. Hallucination check\n"]
    res = [(q, gold, answer_details(q)) for q, gold in QUESTIONS] + [(q, None, answer_details(q)) for q in OUT_OF_SCOPE]
    ins = [r[2]["top_score"] for r in res[:12]]
    oos = [r[2]["top_score"] for r in res[12:]]
    md += [f"**MIN_SCORE = {MIN_SCORE}.** Evidence: the top-1 cosine scores of the three out-of-scope questions are "
           f"{', '.join(f'{x:.4f}' for x in oos)} (highest {max(oos):.4f}); the in-scope questions score from {min(ins):.4f} to "
           f"{max(ins):.4f}. Any threshold in the gap ({max(oos):.4f}, {min(ins):.4f}) separates them on this data; "
           f"{MIN_SCORE} sits near the middle of that gap so that slightly different wordings on either side are less "
           "likely to cross it. With so few questions the gap is narrow, so the value should be re-checked as more "
           "labelled questions arrive.\n",
           "| # | question | expected | top-1 policy | top-1 score | sufficient | answer | correct |", "|---|---|---|---|---|---|---|---|"]
    n_ok = n_ref = wrong_ref = 0
    for n, (q, gold, d) in enumerate(res, 1):
        ans = d["answer"]
        if gold:
            ok = ans.endswith(f"[{gold}]")
            n_ok += ok
            wrong_ref += ans == NO_POLICY
        else:
            ok = ans == NO_POLICY
            n_ref += ok
        md.append(f"| {n} | {q} | {gold or 'refuse'} | {d['top_id']} | {d['top_score']:.4f} | {d['sufficient']} | "
                  f"{ans} | {'✓' if ok else '✗'} |")
    md.append(f"\n**{n_ok} of 12** in-scope questions return the correct policy ID; **{n_ref} of 3** out-of-scope "
              f"questions are refused with exactly `{NO_POLICY}`; MIN_SCORE wrongly refuses **{wrong_ref}** in-scope "
              f"question(s). The {12 - n_ok - wrong_ref} wrong answer(s) cite the wrong policy because retrieval ranked it "
              "first (Q1 and Q12 above); the mock LLM itself never adds facts that are not in the chunk.\n")
    md += ["## 7. RAG versus fine-tuning\n",
           "The care handbook is short, factual and changes often: the 30-minute and 60-minute delay limits, the INR 50 and",
           "INR 100 credits or the INR 2,000 Cash on Delivery cap can be edited any week. With retrieval, an edit to",
           "`policies.md` reaches answers as soon as the 12 chunks are re-embedded (seconds on a laptop), and every answer",
           "cites the exact policy ID, so a person can check it. Fine-tuning would bake the old numbers into the weights,",
           "need new training data and a retraining run for each edit, could still mix up similar rules, and could not",
           "point to the source sentence. Retrieval also lets the system refuse when nothing relevant is found (MIN_SCORE).",
           "A trained model is the better tool for **predicting refund risk (Part B)**: that is a pattern learned from",
           "thousands of labelled orders (delay, rating, basket size), not a rule written anywhere that could be retrieved.",
           "The same holds for **ticket routing (Part C)**, where the labels come from examples, not from a document.\n"]
    open("docs/rag_report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
