"""Part E: the care agent (Perceive -> Reason -> Act -> Observe) with tools and memory.

Rule table (documented in docs/agent_report.md and implemented in reason()):
  R1  empty or whitespace-only message                      -> refuse, no tool
  R2  an ORD... token that is not ORD + exactly six digits  -> refuse (malformed ID), no tool
  R3  well-formed order ID in the message (any category)    -> get_order_details; if it returns an error ->
                                                               polite refusal, no other tool; else
                                                               check_delay_compensation + predict_refund_risk
  R4  no ID, but the message is about lateness/compensation
      and memory holds a last order ID                      -> same tools as R3 on the remembered order
  R5  memory question about who I am / which order          -> no tool; key facts become the first [MEMORY] chunk
  R6  memory question about what I asked earlier           -> no tool; vector-memory recall becomes the first
                                                               [MEMORY] chunk
  R7  introduction only (the whole message is a name/city)  -> no tool; greeting from key facts [MEMORY]
  R8  anything else (a policy question)                     -> search_policy; answer from the top policy if its
                                                               score >= MIN_SCORE, else "No policy found ..."
"""
import re

from src.llm import MIN_SCORE, NO_POLICY, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk,
                       search_policy)

ORDER_TOKEN_RE = re.compile(r"\bORD\d*\b", flags=re.I)
COMP_RE = re.compile(r"\bcompensat\w*\b", flags=re.I)
LATE_RE = re.compile(r"\b(late|delay\w*)\b", flags=re.I)
# "late" that is not about a delivery: "how late can I cancel", "my refund is delayed", "why is my refund late".
NOT_DELIVERY_RE = re.compile(r"\bhow late can\b|\brefund\w*\s+(?:(?:is|was|still|so|very|too|been|has)\s+)*(?:late|delay\w*)\b",
                             flags=re.I)
# Waiting or credit alone is a weaker hint: it counts only if no other topic is named.
WAIT_RE = re.compile(r"\b(wait\w*|credit(?! card))\b", flags=re.I)
OTHER_TOPIC_RE = re.compile(r"\b(refund\w*|money back|cancel\w*|promo\w*|coupon\w*|discount\w*|wrong|missing|cold|stale|"
                            r"spill\w*|debited|deducted|cash|account|app)\b", flags=re.I)
FACT_Q_RE = re.compile(r"\b(remind me (?:of |about )?(?:which|what|my)\b.*\b(?:name|order)|what is my name|who am i|"
                       r"which order)\b", flags=re.I)
RECALL_Q_RE = re.compile(r"\b(what did i ask|asked earlier|earlier about|did i ask)\b", flags=re.I)
# The whole message must be an introduction: a capitalised name, optionally "from <city>", and nothing else.
INTRO_RE = re.compile(r"^\W*(?:(?:[Hh]i|[Hh]ello|[Hh]ey)\b\W*)?(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+[A-Z][a-z]+"
                      r"(?:\s+[A-Z][a-z]+)*(?:,?\s+(?:and\s+(?:[Ii] am|[Ii]'m)\s+)?from\s+[A-Z][A-Za-z ]*)?\W*$")


def about_late_order(text):
    """True if the message concerns a late delivery or compensation (used by rule R4)."""
    if COMP_RE.search(text) or LATE_RE.search(NOT_DELIVERY_RE.sub(" ", text)):
        return True
    return bool(WAIT_RE.search(text) and not OTHER_TOPIC_RE.search(text))


def perceive(message):
    text = message if isinstance(message, str) else ""
    m = ORDER_TOKEN_RE.search(text)
    category, conf = (classify_ticket(text) if text.strip() else (None, 0.0))
    return {"text": text, "order_token": m.group(0).upper() if m else None, "category": category,
            "category_confidence": round(conf, 4)}


def reason(inp, memory):
    """Return (rule, thought, plan) where plan is the ordered list of tool names to call."""
    text, tok = inp["text"], inp["order_token"]
    if not text.strip():
        return "R1", "The message is empty, so there is nothing to act on; refuse politely without tools.", []
    if tok and not ORDER_ID_RE.match(tok):
        return "R2", f"{tok} is not ORD followed by exactly six digits; refuse before calling any tool.", []
    if tok:
        return "R3", (f"The message names order {tok} (category {inp['category']}); look it up first, then check P01 "
                      "compensation and refund risk."), ["get_order_details", "check_delay_compensation",
                                                         "predict_refund_risk"]
    if FACT_Q_RE.search(text):
        return "R5", "This asks what I remember about the customer; answer from the key facts.", []
    if RECALL_Q_RE.search(text):
        return "R6", "This asks about an earlier question; recall the most similar past turn from vector memory.", []
    if about_late_order(text) and memory.fact("last_order_id"):
        oid = memory.fact("last_order_id")
        return "R4", (f"No order ID here, but the customer asks about lateness/compensation and memory holds order "
                      f"{oid}; use it."), ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    if INTRO_RE.match(text):
        return "R7", "The customer is introducing themselves and asks nothing yet; greet them using the key facts.", []
    return "R8", f"A policy question (category {inp['category']}); search the policy handbook.", ["search_policy"]


def _comp_chunk(details, comp):
    d, amt = comp["delay_min"], comp["compensation_inr"]
    s1 = (f"Order {details['order_id']} was delivered {d} minutes after the promised ETA (promised "
          f"{details['promised_eta_min']}, actual {details['actual_delivery_min']} minutes).")
    if amt:
        s2 = f"Under policy P01 the compensation is INR {amt}, added to the wallet automatically within 24 hours."
    else:
        s2 = "Under policy P01 the compensation is INR 0, because the delay is under 30 minutes."
    return {"tag": "P01", "text": f"{s1} {s2}"}


def run_agent(message, session=None):
    """Run one turn. `session` is a Memory (a new one is made if None). Returns {"answer", "trace", ...}."""
    memory = session if session is not None else Memory()
    inp = perceive(message)
    turn = memory.add_user(inp["text"])
    rule, thought, plan = reason(inp, memory)
    trace, tools_called, chunks, answer = [], [], [], None
    oid = inp["order_token"] if rule == "R3" else memory.fact("last_order_id") if rule == "R4" else None

    def call(name, fn, arg, why):
        obs = fn(arg)
        trace.append({"thought": why, "action": name, "action_input": arg, "observation": obs})
        tools_called.append(name)
        return obs

    if rule == "R1":
        answer = "I'm sorry, your message looks empty. Could you tell me what went wrong with your order?"
    elif rule == "R2":
        answer = (f"I'm sorry, {inp['order_token']} is not a valid order ID. Order IDs look like ORD followed by six "
                  "digits, for example ORD000266. Could you check and send it again?")
    elif rule in ("R3", "R4"):
        details = call("get_order_details", get_order_details, oid, thought)
        if "error" in details:
            answer = (f"I'm sorry, I could not find order {oid} in our records. Please check the order ID, and I'll "
                      "be glad to help once I can see the order.")
        else:
            comp = call("check_delay_compensation", check_delay_compensation, oid,
                        f"Order found with delay {details['delay_min']} min; apply P01 thresholds (30 and 60 minutes).")
            risk = call("predict_refund_risk", predict_refund_risk, oid,
                        "Score the refund risk so a high-risk order can be reviewed by a person (P12).")
            chunks.append(_comp_chunk(details, comp))
            chunks.append({"tag": "TOOL", "text": f"Refund risk {risk['risk_probability']} "
                                                  f"(threshold {risk['threshold']}, high risk: {risk['is_high_risk']})."})
    elif rule == "R5":
        chunks.append({"tag": "MEMORY", "text": (
            f"Your name is {memory.fact('name', 'not known yet')} and the order you complained about is "
            f"{memory.fact('last_order_id', 'not known yet')}.")})
        trace.append({"thought": thought, "action": "read_key_facts", "action_input": "name, last_order_id",
                      "observation": dict(memory.key_facts)})
    elif rule == "R6":
        rec = memory.recall(inp["text"], k=2, exclude_turn=turn)
        trace.append({"thought": thought, "action": "recall_vector_memory", "action_input": inp["text"],
                      "observation": [{"turn": r["turn"], "text": r["text"], "score": round(r["score"], 4)} for r in rec]})
        if rec:
            top = rec[0]
            chunks.append({"tag": "MEMORY", "text": f"In turn {top['turn']} you asked: \"{top['text']}\" "
                                                    f"(recalled from vector memory, similarity {top['score']:.4f})."})
    elif rule == "R7":
        chunks.append({"tag": "MEMORY", "text": (
            f"Hello {memory.fact('name', 'there')}, noted that you are from {memory.fact('city', 'your city')}. "
            "How can I help you with your order today?")})
        trace.append({"thought": thought, "action": "read_key_facts", "action_input": "name, city",
                      "observation": dict(memory.key_facts)})
    else:
        res = call("search_policy", search_policy, inp["text"], thought)
        top = res["results"][0] if res["results"] else None
        if top and top["score"] >= MIN_SCORE:
            chunks += [{"tag": r["policy_id"], "text": r["text"]} for r in res["results"]]

    recalled = []
    if answer is None:
        # The prompt always carries the key facts, the buffer view and the recalled turns as extra context.
        if rule not in ("R5", "R6", "R7") and memory.key_facts and chunks:
            chunks.append({"tag": "MEMORY", "text": memory.facts_text()})
        if rule != "R6" and len(memory.vectors) > 1:
            recalled = memory.recall(inp["text"], k=2, exclude_turn=turn)
            if chunks:
                chunks += [{"tag": "MEMORY", "text": f"Recalled turn {r['turn']}: {r['text']}"} for r in recalled]
        prompt = build_prompt(inp["text"], chunks, memory.history_for_prompt())
        answer = mock_llm(prompt)
        trace.append({"thought": "Compose the answer from the first context chunk with mock_llm.",
                      "action": "mock_llm", "action_input": f"prompt with {len(chunks)} context chunks",
                      "observation": answer})
    else:
        trace.append({"thought": thought, "action": "refuse", "action_input": inp["text"], "observation": answer})
    memory.add_ai(answer)
    return {"answer": answer, "trace": trace, "rule": rule, "thought": thought, "tools_called": tools_called,
            "perception": inp, "turn": turn, "buffer_tokens": memory.view_tokens(),
            "dropped_from_view": memory.dropped_turns(),
            "recalled": [{"turn": r["turn"], "score": round(r["score"], 4)} for r in recalled]}
