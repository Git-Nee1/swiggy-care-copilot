"""Part E: runs the scripted 12-turn session, the validation cases and the 8 scenarios; writes docs/agent_report.md.

Run: python -m src.run_agent_report
"""
import json

from src.agent import __doc__ as AGENT_DOC
from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

SCRIPT = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
          "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
          "How do I change my registered mobile number?", "Do Gold members get free delivery?",
          "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
          "Is Cash on Delivery allowed for a 2500 rupee order?",
          "Remind me which order I complained about and what is my name?",
          "What did I ask earlier about changing my number?"]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"only": ["get_order_details"]}),
    ("Where is ORD00026?", {"only": []}),
    ("How long does a card refund take?", {"only": ["search_policy"], "cite": "P02"}),
]
COMPONENT = {"R3": "tools (order table)", "R4": "key facts (last_order_id) + tools", "R5": "key facts",
             "R6": "vector memory recall", "R7": "key facts", "R8": "policy retrieval"}


def j(x):
    return json.dumps(x, default=str)


def main():
    md = ["# Agent report (Part E)\n", "All transcripts and tables are printed by `python -m src.run_agent_report`.\n",
          "## 1. Tools (`src/tools.py`)\n",
          "| tool | returns | on bad input |", "|---|---|---|",
          "| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level | `{\"error\": ...}` if not ORD + six digits, or not found |",
          "| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr (P01: >= 60 min INR 100, >= 30 min INR 50, else INR 0), policy_id | the same error dict |",
          "| `predict_refund_risk(order_id)` | order_id, risk_probability (models/model_v2.pkl via Part A features), threshold, is_high_risk | the same error dict |",
          "| `search_policy(query)` | query, top-3 results (policy_id, score, text) from Part D retrieval | never fails |",
          "\n## 2. Agent loop and rule table (`src/agent.py`)\n",
          "`run_agent(message, session)` runs **Perceive** (raw text, any `ORD...` token by regex, ticket category from "
          "`classify_ticket`), **Reason** (validation first, then the rule table, with a Thought string), **Act** (calls "
          "the chosen tools) and **Observe** (tool results, key facts, the buffer view and recalled turns go into "
          "`build_prompt`, and `mock_llm` writes the answer). Every trace entry has the keys `thought`, `action`, "
          "`action_input`, `observation`.\n",
          "| rule | condition (checked in this order) | tools | first context chunk |", "|---|---|---|---|",
          "| R1 | empty or whitespace-only message | none, polite refusal | - |",
          "| R2 | an `ORD...` token that is not ORD + exactly six digits | none, polite refusal | - |",
          "| R3 | a well-formed order ID in the message, whatever the class | get_order_details; if error -> polite refusal and nothing else; else check_delay_compensation, predict_refund_risk | [P01] delay and INR amount |",
          "| R5 | memory question about name / which order (`remind me which order`, `what is my name`, ...) | none (key facts) | [MEMORY] key facts |",
          "| R6 | memory question about an earlier question (`what did I ask`, `earlier about`) | none (vector recall) | [MEMORY] recalled turn |",
          "| R4 | no ID, message about lateness or compensation (waiting or credit alone counts only if no other topic, such as a refund, is named), and memory has a last order ID | as R3, on the remembered order | [P01] delay and INR amount |",
          "| R7 | introduction only (the whole message is `I am <Name>`, optionally `from <City>`) | none | [MEMORY] greeting from key facts |",
          "| R8 | anything else: a policy question (the class label only decides this path) | search_policy | top policy if score >= MIN_SCORE (0.20), else `No policy found for this question.` |",
          "\nAfter the main chunks, every prompt also carries the key facts and the two most similar recalled turns as "
          "[MEMORY] chunks, and the buffer view (at most 150 approximate tokens) as the conversation so far.\n"]

    # ---- 3. validation
    md += ["## 3. Validation behaviour\n"]
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        md += [f"**Message:** `{msg!r}`  ", f"Rule {r['rule']}; tools called: {r['tools_called'] or 'none'}  ",
               f"**Answer:** {r['answer']}  ", "Trace:", "```json", json.dumps(r["trace"], indent=1, default=str), "```\n"]

    # ---- 4/5. scripted session
    mem = Memory()
    md += ["## 4. Memory (`src/memory.py`)\n",
           f"`Memory` keeps a **conversation buffer** (every turn, role user/AI), **key facts** (name from `I am` / `My "
           f"name is`, city from `from`, the last order ID; every read uses `.get()` with a default) and **vector "
           f"memory** (each user turn embedded with all-MiniLM-L6-v2 with its turn number; `recall(query, k=2)` returns "
           f"the most similar past turns). `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens = whitespace-separated "
           "words); `history_for_prompt()` returns the most recent turns that fit, dropping older ones from the view "
           "only.\n", "## 5. Scripted 12-turn session (one session)\n",
           "| turn | user | answer | rule | tools called | buffer view tokens | turns dropped from view | recalled turns (turn: score) | memory component |",
           "|---|---|---|---|---|---|---|---|---|"]
    results = []
    for i, msg in enumerate(SCRIPT, 1):
        r = run_agent(msg, mem)
        results.append(r)
        rec = r["recalled"]
        if r["rule"] == "R6":
            rec = [{"turn": o["turn"], "score": o["score"]} for o in r["trace"][0]["observation"]]
        assert r["buffer_tokens"] <= MAX_CONTEXT_TOKENS
        md.append(f"| {i} | {msg} | {r['answer']} | {r['rule']} | {', '.join(r['tools_called']) or 'none'} | "
                  f"{r['buffer_tokens']} | {r['dropped_from_view']} ({'yes' if r['dropped_from_view'] else 'no'}) | "
                  f"{'; '.join(f'{x[chr(116)+chr(117)+chr(114)+chr(110)]}: {x[chr(115)+chr(99)+chr(111)+chr(114)+chr(101)]}' for x in rec) or '-'} | "
                  f"{COMPONENT.get(r['rule'], '-')} |")
    t3, t11, t12 = results[2], results[10], results[11]
    rec12 = t12["trace"][0]["observation"][0]
    md += ["", f"- **Turn 3** has no order ID. Rule R4 took `last_order_id = {mem.fact('last_order_id')}` from the "
           f"**key facts** and called the tools: the answer states a delay of "
           f"{t3['trace'][1]['observation']['delay_min']} minutes and INR {t3['trace'][1]['observation']['compensation_inr']}.",
           f"- **Turn 11** is answered from the **key facts** (name {mem.fact('name')}, order {mem.fact('last_order_id')}) "
           f"while {t11['dropped_from_view']} older buffer entries (user and AI messages), including user turns 1 and 2 where those facts were said, are already "
           "dropped from the buffer view.",
           f"- **Turn 12** is answered from **vector memory**: recall returned turn {rec12['turn']} (\"{rec12['text']}\") with "
           f"cosine similarity {rec12['score']}.",
           f"- The buffer view never exceeds {MAX_CONTEXT_TOKENS} tokens (asserted in the code); older turns are first "
           f"dropped at user turn {next(i for i, r in enumerate(results, 1) if r['dropped_from_view'])}.\n",
           "Full trace of turn 3:\n", "```json", json.dumps(t3["trace"], indent=1, default=str), "```\n"]

    # ---- 6. scenarios
    md += ["## 6. Scenario evaluation (fresh session each)\n",
           "| # | message | tools called | delay (min) | compensation (INR) | answer | expected | match |",
           "|---|---|---|---|---|---|---|---|"]
    n_ok = 0
    for n, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), None)
        ok = True
        if "delay" in exp:
            ok = comp is not None and comp["delay_min"] == exp["delay"] and comp["compensation_inr"] == exp["inr"]
            if "policy" in exp:
                ok = ok and comp["policy_id"] == exp["policy"] and r["answer"].endswith("[P01]")
        if "only" in exp:
            ok = r["tools_called"] == exp["only"]
        if "cite" in exp:
            ok = ok and r["answer"].endswith(f"[{exp['cite']}]")
        n_ok += ok
        md.append(f"| {n} | {msg} | {', '.join(r['tools_called']) or 'none'} | {comp['delay_min'] if comp else '-'} | "
                  f"{comp['compensation_inr'] if comp else '-'} | {r['answer']} | {j(exp)} | {'✓' if ok else '✗'} |")
    md.append(f"\n**{n_ok} of {len(SCENARIOS)} scenarios match the expected result.**\n")
    md += ["## 7. Single agent or several\n",
           "I built one agent because every request here is short and touches a small, fixed set of four cheap tools; a",
           "single rule table keeps the behaviour predictable and testable (each scenario maps to exactly one rule), and",
           "one memory object is shared without any hand-off. Splitting would add routing overhead and more places for",
           "facts to get lost, with no gain at this size. I would split it when the tools or volume grow: for example a",
           "**Triage agent** (classifies the ticket and validates IDs, hands over category, order ID and key facts), an",
           "**Order agent** (order lookup, P01 compensation and refund risk, hands over the computed amounts and risk flag)",
           "and a **Policy agent** (retrieval and grounded answers, hands back the cited answer), plus a human-review step",
           "for orders flagged high risk (P12). That makes sense once each part needs its own model, permissions (the order",
           "agent touches payments) or scaling, or when different teams own them.\n"]
    open("docs/agent_report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
