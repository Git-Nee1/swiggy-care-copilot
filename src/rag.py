"""Part D: chunking, embeddings, cosine similarity, a plain-file vector store and retrieval."""
import json
import os
import re

import numpy as np

from src.text import EMBED_DIM, STOP_WORDS, clean_text, embed

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
CHUNK_SIZE = 200


def load_policies(path=POLICIES_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text):
    """One chunk per '## Pxx - Title' section. Each chunk keeps its policy ID and its character span."""
    chunks = []
    heads = list(re.finditer(r"^## (P\d{2}) - (.+)$", text, flags=re.M))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end].strip()
        chunks.append({"id": m.group(1), "policy_id": m.group(1), "title": m.group(2).strip(),
                       "text": f"{m.group(1)} - {m.group(2).strip()}. {body}", "start": m.start(), "end": end})
    return chunks


def fixed_chunks(text, size=CHUNK_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (no overlap, no regard for words)."""
    return [{"id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def cosine_sim(a, b):
    """Cosine similarity = (a . b) / (|a| |b|), written out with the dot product and vector magnitudes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def embed_chunks(chunks):
    X = embed([c["text"] for c in chunks])
    assert X.shape[1] == EMBED_DIM
    return X


def build_store(path=STORE_PATH):
    """Embed the 12 section chunks and save them as JSON lines: chunk id, policy id, text, vector."""
    chunks = section_chunks(load_policies())
    X = embed_chunks(chunks)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, X):
            f.write(json.dumps({"id": c["id"], "policy_id": c["policy_id"], "text": c["text"],
                                "vector": [round(float(x), 7) for x in v]}) + "\n")
    return path


_cache = {}


def load_store(path=STORE_PATH):
    if path not in _cache:
        if not os.path.exists(path):
            build_store(path)
        with open(path, encoding="utf-8") as f:
            _cache[path] = [json.loads(line) for line in f]
    return _cache[path]


def retrieve(query, k=3, store=None):
    """Embed the query, score every chunk by cosine_sim, return the top k as dicts sorted by descending score.

    `store` is a list of entries with id, text and vector (default: the persisted section store).
    """
    store = load_store() if store is None else store
    q = embed([query])[0]
    scored = [{"id": e["id"], "text": e["text"], "score": cosine_sim(q, e["vector"])} for e in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def keyword_tokens(s):
    return {t for t in clean_text(s) if t not in STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Baseline: score = number of distinct query words (lowercased, stop words removed) present in the chunk."""
    q = keyword_tokens(query)
    scored = [{"id": c["id"], "text": c["text"], "score": len(q & keyword_tokens(c["text"]))} for c in chunks]
    return sorted(scored, key=lambda r: -r["score"])[:k]  # stable sort: ties keep handbook order
