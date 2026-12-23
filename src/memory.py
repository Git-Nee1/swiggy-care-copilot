"""Part E: conversation memory: buffer, key facts and vector memory with a context-window guard."""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

NAME_RE = re.compile(r"\b(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+([A-Z][a-z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b", flags=re.I)


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Three parts: a conversation buffer, a key-facts dictionary and a vector memory of user turns."""

    def __init__(self):
        self.buffer = []        # every turn: {"role": "user" | "AI", "text": ...}
        self.key_facts = {}     # name, city, last_order_id
        self.vectors = []       # {"turn": n, "text": ..., "vector": ...} for every user turn
        self.turn = 0

    def add_user(self, text):
        """Store a user turn, update key facts and embed it into vector memory. Returns the turn number."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        m = NAME_RE.search(text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = CITY_RE.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        m = ORDER_RE.search(text)
        if m:
            self.key_facts["last_order_id"] = m.group(0).upper()
        if text.strip():
            self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text])[0]})
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def fact(self, key, default=None):
        """Read a key fact safely (never raises for a missing fact)."""
        return self.key_facts.get(key, default)

    def facts_text(self):
        return (f"Customer name: {self.key_facts.get('name', 'unknown')}; city: {self.key_facts.get('city', 'unknown')}; "
                f"last order mentioned: {self.key_facts.get('last_order_id', 'none')}.")

    def recall(self, query, k=2, exclude_turn=None):
        """Return the k past user turns most similar to the query: [{"turn", "text", "score"}], best first."""
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])}
                  for v in self.vectors if v["turn"] != exclude_turn]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self):
        """The most recent turns whose total approximate token count fits in MAX_CONTEXT_TOKENS.

        Older turns are dropped from this view only; the buffer, key facts and vectors keep everything."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = n_tokens(t["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.insert(0, t)
            used += n
        return view

    def view_tokens(self):
        return sum(n_tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_turns(self):
        return len(self.buffer) - len(self.history_for_prompt())
