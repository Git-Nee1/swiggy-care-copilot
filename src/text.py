"""Part C: ticket text cleaning, TF-IDF helper, embeddings and the routing classifier."""
import math
import os
import re
import string

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status",
              "wrong_or_missing_item"]
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_WEIGHTS = os.path.join("models", "ticket_mlp_v1.pt")
# Chosen in Part C task 6 (see docs/text_report.md): "tfidf" or "mlp".
ROUTING_CLASSIFIER = "mlp"

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
ORDER_RE = re.compile(r"(order\s*)?#?\bord\d+\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
PUNCT_DIGIT_RE = re.compile(r"[%s0-9]" % re.escape(string.punctuation))
STOP_WORDS = ENGLISH_STOP_WORDS
_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase; remove web addresses, order references, mentions and hashtags; remove punctuation and
    digits; tokenise on whitespace. Returns a list of word tokens."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = PUNCT_DIGIT_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then drop English stop words (scikit-learn's list), then Porter stemming."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def light_clean(s):
    """Lightly cleaned text for sentence embeddings (clean_text joined back, no stop-word removal or stemming)."""
    return " ".join(clean_text(s))


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index` of `corpus` (a list of token lists).

    tf = count of term in the document / total terms in the document
    idf = ln(total documents / documents containing the term)
    """
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / df) if df else 0.0
    return tf * idf


_cache = {}


def get_embedder():
    """Load all-MiniLM-L6-v2 once (downloaded from Hugging Face on first use, then cached locally)."""
    if "embedder" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["embedder"] = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    return _cache["embedder"]


def embed(texts):
    """Encode a list of strings into a (n, 384) float32 matrix."""
    X = get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert X.shape[1] == EMBED_DIM
    return X


def build_mlp(in_dim=EMBED_DIM, hidden=128, n_classes=len(CATEGORIES), dropout=0.3):
    """Two nn.Linear layers with ReLU and dropout between them."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


def _classify_tfidf(text):
    import joblib
    if "tfidf" not in _cache:
        _cache["tfidf"] = joblib.load(TFIDF_MODEL)
    pipe = _cache["tfidf"]
    proba = pipe.predict_proba([text])[0]
    i = int(np.argmax(proba))
    return str(pipe.classes_[i]), float(proba[i])


def _classify_mlp(text):
    import torch
    if "mlp" not in _cache:
        net = build_mlp()
        net.load_state_dict(torch.load(MLP_WEIGHTS))
        net.eval()
        _cache["mlp"] = net
    with torch.no_grad():
        logits = _cache["mlp"](torch.tensor(embed([light_clean(text)])))
        proba = torch.softmax(logits, dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return CATEGORIES[i], float(proba[i])


def classify_ticket(text):
    """Route a ticket: returns (category, confidence) from the chosen classifier."""
    return _classify_tfidf(text) if ROUTING_CLASSIFIER == "tfidf" else _classify_mlp(text)
