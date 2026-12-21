"""Part D: prompt builder, deterministic mock LLM and the grounded answer() function."""
import os
import re

from src.rag import retrieve
from src.text import STOP_WORDS

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT (no policy passed the relevance threshold)"
# Minimum top-1 cosine score for the context to count as sufficient. Chosen from evidence in
# docs/rag_report.md: the highest out-of-scope top-1 score is 0.1769 and the lowest in-scope is 0.2352.
MIN_SCORE = 0.20
MAX_WORDS = 80


def _system_prompt():
    with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
        return f.read().strip()


def _split_static(static):
    parts = re.split(r"^### (Goal|Constraint|Format|Example)\s*$", static, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def build_prompt(query, chunks, history=None):
    """Assemble the prompt with the labelled sections Goal, Context, Constraint, Format and Example.

    chunks: list of dicts with "tag" (a policy ID such as P05, or MEMORY, or a tool tag) and "text".
            An empty list marks the context as INSUFFICIENT.
    history: optional list of {"role", "text"} turns (the memory buffer view), added after the Context.
    """
    s = _split_static(_system_prompt())
    if chunks:
        context = "\n".join(f"[{c['tag']}] {' '.join(str(c['text']).split())}" for c in chunks)
    else:
        context = INSUFFICIENT
    hist = "\n".join(f"{t['role']}: {t['text']}" for t in (history or [])) or "(none)"
    return (f"### Goal\n{s['Goal']}\n\n### Context\n{context}\n\n### Conversation so far\n{hist}\n\n"
            f"### Constraint\n{s['Constraint']}\n\n### Format\n{s['Format']}\n\n### Example\n{s['Example']}\n\n"
            f"### Question\n{query}\n\n### Answer\n")


def _section(prompt, name):
    m = re.search(rf"^### {name}\n(.*?)(?=^### |\Z)", prompt, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def _words(s):
    """Lowercased non-stop words longer than 2 letters, with a plural 's' removed (orders -> order)."""
    return {re.sub(r"(?<=[a-z]{3})s$", "", w) for w in re.findall(r"[a-z0-9]+", s.lower())
            if len(w) > 2 and w not in STOP_WORDS}


def mock_llm(prompt):
    """Deterministic stand-in for an LLM. It reads only the prompt it is given:

    - if the Context section is marked INSUFFICIENT, it returns exactly NO_POLICY;
    - otherwise it takes the FIRST context chunk, keeps the (at most two) sentences of that chunk that share
      the most words with the Question (in their original order), trims to under 80 words, and ends with the
      chunk's source tag in square brackets, e.g. [P05] or [MEMORY].
    No randomness and no network: the same prompt always gives the same answer.
    """
    context = _section(prompt, "Context")
    if not context or context.startswith("INSUFFICIENT"):
        return NO_POLICY
    first = context.splitlines()[0]
    m = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not m:
        return NO_POLICY
    tag, text = m.group(1), m.group(2)
    text = re.sub(r"^P\d{2} - [^.]+\.\s*", "", text)  # drop the policy title
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    q = _words(_section(prompt, "Question"))
    ranked = sorted(range(len(sentences)), key=lambda i: (-len(q & _words(sentences[i])), i))
    keep = sorted(ranked[:2])
    body = " ".join(sentences[i] for i in keep)
    words = body.split()
    if len(words) > MAX_WORDS - 2:
        body = " ".join(words[:MAX_WORDS - 3]) + " ..."
    return f"{body} [{tag}]"


def answer_details(query, history=None, k=3):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt and call mock_llm. Returns a dict."""
    hits = retrieve(query, k=k)
    sufficient = bool(hits) and hits[0]["score"] >= MIN_SCORE
    chunks = [{"tag": h["id"], "text": h["text"]} for h in hits] if sufficient else []
    prompt = build_prompt(query, chunks, history)
    return {"answer": mock_llm(prompt), "top_score": hits[0]["score"] if hits else 0.0,
            "top_id": hits[0]["id"] if hits else None, "sufficient": sufficient, "hits": hits, "prompt": prompt}


def answer(query, history=None):
    """Grounded answer to a policy question (string), or exactly NO_POLICY when no policy is relevant enough."""
    return answer_details(query, history)["answer"]
