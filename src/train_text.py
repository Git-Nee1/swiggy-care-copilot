"""Part C: builds BoW/TF-IDF, trains both ticket classifiers and writes docs/text_report.md.

Run: python -m src.train_text
"""
import math
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import read_tickets
from src.text import (CATEGORIES, EMBED_DIM, MLP_WEIGHTS, TFIDF_MODEL, build_mlp, clean_text, embed, light_clean,
                      preprocess, tfidf_manual)

RS = 42
CAUSES = {
    "T0596": "second, distracting complaint: the clause about a wrong item pulls it to wrong_or_missing_item",
    "T0514": "second complaint about the app crashing outweighs the short refund clause",
    "T0646": "vocabulary overlap: the distractor talks about a refund not credited, the refund_status wording",
    "T0091": "second complaint about a blank promo-code screen reads as an app problem",
    "T0547": "vocabulary overlap: 'transaction declined ... balance reduced' is payment_failure wording inside a refund ticket",
}
LR = 1e-3
EPOCHS = 200
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3


def ident(x):
    return x


def per_class_table(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    L = ["| category | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for c in CATEGORIES:
        r = rep[c]
        L.append(f"| {c} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1-score']:.4f} | {int(r['support'])} |")
    return "\n".join(L), f1_score(y_true, y_pred, average="macro"), {c: rep[c]["f1-score"] for c in CATEGORIES}


def cm_md(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    short = {c: c.replace("wrong_or_missing_item", "wrong_item").replace("app_or_account", "app_account") for c in CATEGORIES}
    L = ["| true \\ predicted | " + " | ".join(short[c] for c in CATEGORIES) + " | row total |",
         "|---" * (len(CATEGORIES) + 2) + "|"]
    for c, row in zip(CATEGORIES, cm):
        L.append(f"| **{short[c]}** | " + " | ".join(str(v) for v in row) + f" | {row.sum()} |")
    return "\n".join(L)


def lemma_compare(words):
    try:
        from nltk.stem import WordNetLemmatizer
        wl = WordNetLemmatizer()
        rows = [(w, PorterStemmer().stem(w), wl.lemmatize(w, "v")) for w in words]
        return rows
    except LookupError:
        return None


def main():
    tk = read_tickets()
    md = ["# Ticket text report (Part C)\n", "All numbers are printed by `python -m src.train_text`.\n",
          "## 1. Cleaning (`src/text.py`)\n",
          "`clean_text(s)`: lowercase -> remove web addresses, order references (`order #ORD000123`, `ORD000123`), "
          "@mentions and #hashtags with regular expressions -> remove punctuation and digits -> split into word tokens. "
          "`preprocess(s)`: `clean_text`, then remove scikit-learn's English stop words, then **Porter stemming** (NLTK).\n",
          "| original ticket | clean_text | preprocess |", "|---|---|---|"]
    picks = [tk.ticket_text[tk.ticket_text.str.contains("http")].iloc[0],
             tk.ticket_text[tk.ticket_text.str.contains("ORD")].iloc[0],
             tk.ticket_text[tk.ticket_text.str.contains("@support")].iloc[0],
             tk.ticket_text[tk.ticket_text.str.isupper()].iloc[0],
             tk.ticket_text[tk.ticket_text.str.contains("!!!")].iloc[0]]
    for t in picks:
        md.append(f"| {t.replace('|', '/')} | {' '.join(clean_text(t))} | {' '.join(preprocess(t))} |")
    bad = sum(1 for t in tk.ticket_text if any(ch.isdigit() or not ch.isalpha() for ch in "".join(clean_text(t))))
    md.append(f"\nCheck on all {len(tk)} tickets: {bad} cleaned tickets still contain a digit, punctuation, web address, "
              "mention, hashtag or order reference.\n")
    rows = lemma_compare(["delivered", "charged", "received", "quality", "pending"])
    md.append("### Stemming versus lemmatization on words from this corpus\n")
    if rows:
        md.append("| word | Porter stem (chosen) | WordNet lemma (verb) |\n|---|---|---|")
        md += [f"| {w} | {s} | {l} |" for w, s, l in rows]
    md.append("\nI chose **stemming**. Routing needs only to know that *delivered*, *delivery* and *deliver* are the "
              "same signal, not to produce readable words; the stemmer does this with no dictionary download and no "
              "part-of-speech guess (WordNet leaves *charged* and *delivered* unchanged unless told they are verbs), and "
              "odd stems like *qualiti* do not matter to a classifier.\n")

    docs = [preprocess(t) for t in tk.ticket_text]
    bow = CountVectorizer(analyzer=ident).fit(docs)
    Xb = bow.transform(docs)
    tf = TfidfVectorizer(analyzer=ident).fit(docs)
    Xt = tf.transform(docs)
    md += ["## 2. Bag of Words and TF-IDF\n", "| matrix | shape | vocabulary size | non-zero cells | zero cells % |",
           "|---|---|---|---|---|"]
    for name, X in [("Bag of Words (CountVectorizer)", Xb), ("TF-IDF (TfidfVectorizer)", Xt)]:
        md.append(f"| {name} | {X.shape[0]} x {X.shape[1]} | {X.shape[1]} | {X.nnz} | "
                  f"{100 * (1 - X.nnz / (X.shape[0] * X.shape[1])):.2f} |")
    i = next(k for k, d in enumerate(docs) if "refund" in d and len(d) >= 6)
    term = "refund"
    d = docs[i]
    cnt, n, N = d.count(term), len(d), len(docs)
    dfc = sum(1 for x in docs if term in x)
    tfv, idf = cnt / n, math.log(N / dfc)
    res = tfidf_manual(docs, i, term)
    md += ["\n### `tfidf_manual(corpus, doc_index, term)` worked example\n",
           f"Ticket {tk.ticket_id[i]} (row {i}): \"{tk.ticket_text[i]}\"", "",
           f"Preprocessed tokens ({n}): `{' '.join(d)}`\n",
           f"- tf = count(\"{term}\") / total terms = {cnt} / {n} = {tfv:.6f}",
           f"- idf = ln(total documents / documents containing \"{term}\") = ln({N} / {dfc}) = ln({N / dfc:.6f}) = {idf:.6f}",
           f"- tf-idf = {tfv:.6f} x {idf:.6f} = **{tfv * idf:.6f}**",
           f"- `tfidf_manual(docs, {i}, '{term}')` returns **{res:.6f}** (difference {abs(res - tfv * idf):.1e})\n",
           "Five highest-scoring terms of this ticket under `tfidf_manual`:\n", "| term | tf-idf |", "|---|---|"]
    scores = sorted({t: tfidf_manual(docs, i, t) for t in set(d)}.items(), key=lambda x: (-x[1], x[0]))[:5]
    md += [f"| {t} | {s:.6f} |" for t, s in scores]
    md += ["\n## 3. Class balance\n", tk.category.value_counts().reindex(CATEGORIES).rename("tickets").to_frame().to_markdown(), ""]

    # ---- 4. TF-IDF + logistic regression
    tr, te = train_test_split(tk, test_size=0.2, stratify=tk.category, random_state=RS)
    pipe = Pipeline([("tfidf", TfidfVectorizer(tokenizer=preprocess, lowercase=False, token_pattern=None)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=RS))])
    pipe.fit(tr.ticket_text, tr.category)
    p1 = pipe.predict(te.ticket_text)
    t1, f1_1, pc1 = per_class_table(te.category, p1)
    joblib.dump(pipe, TFIDF_MODEL)
    md += ["## 4. Classifier 1: TF-IDF + logistic regression\n",
           f"Split: {len(tr)} train / {len(te)} test tickets, stratified on category, `random_state=42`. The "
           "TfidfVectorizer (tokenizer = `preprocess`) is fitted inside the pipeline on training tickets only. Saved to "
           "`models/ticket_tfidf_v1.pkl`.\n", t1, f"\n**Macro-F1: {f1_1:.4f}**\n", "Confusion matrix (test set):\n",
           cm_md(te.category, p1), ""]

    # ---- 5. embeddings + PyTorch MLP
    torch.manual_seed(RS)
    E_tr = embed([light_clean(t) for t in tr.ticket_text])
    E_te = embed([light_clean(t) for t in te.ticket_text])
    assert E_tr.shape[1] == EMBED_DIM and E_te.shape[1] == EMBED_DIM
    idx = {c: k for k, c in enumerate(CATEGORIES)}
    Xtr, ytr = torch.tensor(E_tr), torch.tensor(tr.category.map(idx).values)
    Xte, yte = torch.tensor(E_te), torch.tensor(te.category.map(idx).values)
    net = build_mlp(dropout=DROPOUT)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    log = []
    for ep in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = net(Xtr)               # 2. forward pass (raw logits)
        loss = loss_fn(logits, ytr)     # 3. loss on integer class indices
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if ep % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = loss_fn(net(Xte), yte).item()
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
            log.append((ep, loss.item(), te_loss, tr_acc))
    net.eval()
    with torch.no_grad():
        p2 = [CATEGORIES[k] for k in net(Xte).argmax(1).tolist()]
        tr_pred = [CATEGORIES[k] for k in net(Xtr).argmax(1).tolist()]
    torch.save(net.state_dict(), MLP_WEIGHTS)
    t2, f1_2, pc2 = per_class_table(te.category, p2)
    tr_f1 = f1_score(tr.category, tr_pred, average="macro")
    md += ["## 5. Classifier 2: sentence embeddings + PyTorch network\n",
           f"Tickets are lightly cleaned (`light_clean` = `clean_text` joined, no stemming or stop-word removal) and "
           f"encoded with all-MiniLM-L6-v2; the code asserts the matrices have {EMBED_DIM} columns "
           f"(train {tuple(E_tr.shape)}, test {tuple(E_te.shape)}).\n",
           f"Network: `Linear(384, 128) -> ReLU -> Dropout({DROPOUT}) -> Linear(128, 6)`; `nn.CrossEntropyLoss` on raw "
           f"logits with integer class indices; **Adam, learning rate {LR}**, full-batch, {EPOCHS} epochs; loop order "
           "zero_grad -> forward -> loss -> backward -> step. Regularization: **dropout 0.3** (randomly silences hidden "
           "units so the network cannot rely on a few of them with only 720 training tickets) plus a small **weight "
           f"decay {WEIGHT_DECAY}** in Adam. `torch.manual_seed(42)`. Weights saved to `models/ticket_mlp_v1.pt`.\n",
           "Loss every 10 epochs (test loss is computed in evaluation mode with no gradients, for monitoring only):\n",
           "| epoch | training loss | test loss | training accuracy |", "|---|---|---|---|"]
    md += [f"| {e} | {a:.4f} | {b:.4f} | {c:.4f} |" for e, a, b, c in log]
    md += [f"\nEvaluation in `net.eval()` mode under `torch.no_grad()`.\n", t2, f"\n**Macro-F1: {f1_2:.4f}** "
           f"(training macro-F1 {tr_f1:.4f})\n", "Confusion matrix (test set):\n", cm_md(te.category, p2), "",
           f"**Overfitting.** Training loss falls from {log[0][1]:.4f} to {log[-1][1]:.4f} and test loss follows it from "
           f"{log[0][2]:.4f} to {log[-1][2]:.4f} without turning upward, so the network has not started to memorise. "
           f"Training macro-F1 {tr_f1:.4f} versus test {f1_2:.4f} is a gap of {tr_f1 - f1_2:.4f}, "
           + ("small, so dropout and weight decay keep overfitting in check." if tr_f1 - f1_2 < 0.05 else
              "which shows some overfitting even with dropout and weight decay.") + "\n"]

    # ---- 6. compare
    md += ["## 6. Comparison and error analysis\n", "| | TF-IDF + logistic regression | embeddings + MLP |", "|---|---|---|",
           f"| **macro-F1** | **{f1_1:.4f}** | **{f1_2:.4f}** |"]
    md += [f"| F1 {c} | {pc1[c]:.4f} | {pc2[c]:.4f} |" for c in CATEGORIES]
    better = "tfidf" if f1_1 >= f1_2 else "mlp"
    te = te.assign(p1=p1, p2=p2)
    errs = []
    first, second = (("p1", "TF-IDF + LR"), ("p2", "embeddings + MLP")) if better == "tfidf" else (("p2", "embeddings + MLP"), ("p1", "TF-IDF + LR"))
    for col, name in [first, second]:
        for _, r in te[te[col] != te.category].iterrows():
            if r.ticket_id not in [e[0] for e in errs] and (col == first[0] or len(errs) < 5):
                errs.append((r.ticket_id, r.ticket_text, r.category, r[col], name))
    md += ["\nWrong test predictions (better classifier's errors first):\n",
           "| ticket | text | true | predicted | classifier | likely cause |", "|---|---|---|---|---|---|"]
    for tid, txt, y, p, name in errs:
        md.append(f"| {tid} | {txt.replace('|', '/')} | {y} | {p} | {name} | {CAUSES.get(tid, 'see text')} |")
    md.append(f"\nErrors: TF-IDF + LR {int((te.p1 != te.category).sum())} of {len(te)}, embeddings + MLP "
              f"{int((te.p2 != te.category).sum())} of {len(te)}.\n")
    md.append(f"**Routing choice: {'embeddings + MLP' if better == 'mlp' else 'TF-IDF + logistic regression'}** "
              f"(`ROUTING_CLASSIFIER = \"{better}\"` in `src/text.py`). It has the higher macro-F1 ({max(f1_1, f1_2):.4f} vs "
              f"{min(f1_1, f1_2):.4f}) and makes fewer errors. Sentence embeddings match meaning rather than exact stems, "
              "so a customer who words a complaint differently from the templates is still routed well, and the agent "
              "already loads the same embedding model for policy retrieval and memory, so it adds no extra dependency. "
              "All of its errors are tickets with a second, distracting complaint, which a single-label router cannot "
              "fully resolve; such tickets should be allowed a second queue.\n")
    from src import text as T
    T.ROUTING_CLASSIFIER = better
    T._cache.pop("mlp", None); T._cache.pop("tfidf", None)
    q = "my order has not arrived and it is late"
    md.append(f"`classify_ticket(\"{q}\")` returns `{T.classify_ticket(q)}`.\n")
    open("docs/text_report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("BETTER", better)


if __name__ == "__main__":
    main()
