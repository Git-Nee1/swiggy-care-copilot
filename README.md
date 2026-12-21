# Swiggy Care Copilot

## Overview

One Python repository that predicts refund risk for food-delivery orders, routes care tickets, answers policy
questions from a care handbook without inventing rules, and joins all of it in a tool-using agent with memory,
served through a local FastAPI app. All data is **synthetic**, produced by `src/generate_data.py` (seed 2604); it
imitates a food-delivery care operation and contains no real customer data. Money is in INR everywhere.

| Part | What it builds | Code | Report |
|---|---|---|---|
| A | audit, cleaning, feature engineering | `src/data.py`, `src/features.py`, `src/report_a.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | customer segments, refund-risk models, threshold, fairness, versioning | `src/segments.py`, `src/train.py`, `src/predict.py`, `src/report_b.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C | ticket cleaning, BoW/TF-IDF, two ticket classifiers | `src/text.py`, `src/train_text.py` | `docs/text_report.md` |
| D | chunking, embeddings, retrieval, prompt and mock LLM | `src/rag.py`, `src/llm.py`, `src/eval_rag.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | agent tools, memory, agent loop | `src/tools.py`, `src/memory.py`, `src/agent.py`, `src/run_agent_report.py` | `docs/agent_report.md` |
| F | API, batch vs real-time, model card | `app.py`, `src/predict.py`, `src/api_demo.py` | `docs/api_log.md`, this README |

Everything runs on a laptop CPU for free. The "LLM" is a deterministic Python function (`mock_llm` in
`src/llm.py`); no API key, account or cloud service is used, and the API runs on localhost only.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded once, without a key, from the
public Hugging Face model hub on first use and then cached locally. macOS: run `brew install libomp` before using
XGBoost. Every command below is run from the repository root.

## How to reproduce

Run these commands in this order; each one regenerates the files listed.

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # data/processed/orders_clean.csv
python -m src.features           # data/processed/orders_features.csv
python -m src.report_a           # docs/data_audit.md, docs/eda_findings.md
python -m src.segments           # data/processed/orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train              # models/model_v1.pkl, model_v2.pkl, model_registry.md, train_summary.json,
                                 # RISK_THRESHOLD in src/predict.py, docs/_modelling_generated.md
python -m src.report_b           # docs/modelling_report.md
python -m src.train_text         # models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, docs/text_report.md
python -m src.eval_rag           # data/processed/policy_store.jsonl, docs/rag_report.md
python -m src.run_agent_report   # docs/agent_report.md
uvicorn app:app --host 127.0.0.1 --port 8000   # terminal 1: start the API
python -m src.api_demo           # terminal 2: docs/api_log.md, data/processed/batch_predictions.csv
```

`src/train.py` takes about 2-3 minutes on 4 CPU cores (grid and randomized search); everything else takes seconds.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── app.py                      # Part F: FastAPI app
├── data/
│   ├── raw/                    # orders.csv, tickets.csv, policies.md (generator output, never edited)
│   └── processed/              # orders_clean, orders_features, orders_model, customer_segments,
│                               # policy_store.jsonl, batch_predictions
├── notebooks/                  # optional, empty
├── src/
│   ├── generate_data.py        # the given generator, unchanged
│   ├── data.py, features.py    # Part A
│   ├── report_a.py             # Part A reports
│   ├── segments.py, train.py   # Part B
│   ├── report_b.py             # Part B report
│   ├── predict.py              # Parts B and F (load_model, predict_one, predict_batch, RISK_THRESHOLD)
│   ├── text.py, train_text.py  # Part C (classify_ticket, embeddings)
│   ├── rag.py, llm.py          # Part D (retrieve, build_prompt, mock_llm, answer)
│   ├── eval_rag.py             # Part D report
│   ├── tools.py, memory.py, agent.py, run_agent_report.py   # Part E
│   └── api_demo.py             # Part F request log and timing
├── models/                     # segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl,
│                               # ticket_mlp_v1.pt, model_registry.md, train_summary.json
├── prompts/system_prompt.md    # Part D static prompt
└── docs/                       # data_audit, eda_findings, modelling_report, text_report, rag_report,
                                # agent_report, api_log
```

## Versions used

Python 3.13.18, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.7.2, XGBoost 3.5.0, PyTorch 2.16.0 (CPU),
sentence-transformers 6.3.0, FastAPI 0.168.4, uvicorn 0.58.0 (full pins in `requirements.txt`). The brief's
reference run used pandas 3.1.1; the generated files match its reference table exactly (4,080 rows, 80 duplicates,
4,000 unique orders, 1,048 customers, 169 / 195 missing ratings / ages, 427 refunds = 10.675 percent, 900
tickets), and the Part E orders show the promised/actual minutes quoted in the brief (for example ORD000266:
30 / 134).

## Results summary

| area | metric | value | source |
|---|---|---|---|
| Part B champion: tuned random forest (`models/model_v2.pkl`) | CV average precision (5-fold, train) | 0.4047 | modelling_report.md §5 |
| | test ROC AUC | 0.7895 | §5, §9 |
| | test precision / recall / F1 at RISK_THRESHOLD = 0.2 | 0.4043 / 0.4471 / 0.4246 | §6 |
| | test cost at 0.2 (FP INR 15, FN INR 120) | INR 6,480 (vs INR 8,400 at 0.5) | §6 |
| Part C classifier 1: TF-IDF + logistic regression | test macro-F1 | 0.9500 | text_report.md §4 |
| Part C classifier 2: MiniLM embeddings + PyTorch MLP (used for routing) | test macro-F1 | 0.9778 | §5 |
| Part D semantic retrieval, section chunks | hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | rag_report.md §4 |
| Part D semantic retrieval, fixed 200-char chunks | hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | §4 |
| Part D keyword baseline | hit@1 / hit@3 | 5/12 (41.7%) / 8/12 (66.7%) | §4 |
| Part D grounded answers | correct policy / out-of-scope refused | 10 of 12 / 3 of 3 | §6 |
| Part E agent | scenarios matching expected result | 8 of 8 | agent_report.md §6 |

## Model card

**Model:** `models/model_v2.pkl`, a random forest (300 trees, max_depth 4, min_samples_leaf 10, max_features 0.5)
chosen by 5-fold cross-validated average precision; decision threshold `RISK_THRESHOLD = 0.2`. Baseline
`models/model_v1.pkl` is a logistic regression.

**Intended use:** rank delivered orders by the chance that the customer will ask for a refund, so care staff can
reach out proactively (batch list) or prioritise a live ticket (real-time). It only triggers a human check or a
goodwill gesture; it must not be used to deny refunds, compensation or service.

**Data:** synthetic orders from `src/generate_data.py` (4,000 unique orders, 1,048 customers, 10 Indian cities,
January to June 2026, 10.675 percent refunds). Duplicates removed, missing ratings and ages filled with medians,
high-value orders flagged (see `docs/data_audit.md`). 80/20 stratified split, `random_state=42`.

**Metrics (test set, 800 orders, 85 refunds):** ROC AUC 0.7895; at threshold 0.2: precision 0.4043, recall
0.4471, F1 0.4246 (38 of 85 refunds caught, 56 false alarms). The always-no-refund baseline has accuracy 0.8938
and recall 0, which is why accuracy is not used.

**Fairness (city tier, test set, threshold 0.2):** predicted-risky share Metro 0.1025 vs Tier-2 0.1747 (gap
0.0722); recall 0.4328 vs 0.5000 (gap 0.0672); precision 0.4462 vs 0.3103 (gap 0.1358). Tier-2 has only 166
test orders and 18 positives, so the gaps are indicative only. The higher Tier-2 flag rate follows its higher real
refund rate (13.1 vs 10.1 percent); the precision gap means more false alarms for Tier-2 customers and is watched.

**Known limitations:** synthetic data, so real-world performance is unknown; recall is modest (most refunds are
driven by delay and rating, and the rest is noise); the threshold was picked on the test set (stated in the
report), so its cost is slightly optimistic; cleaning statistics and segments were computed on all rows; a
customer's segment is fixed at training time; policy retrieval misses two of twelve paraphrased questions; the
agent's rule table is keyword-based and the mock LLM only extracts sentences.

**Human oversight rule:** no automatic rejection of a refund or ticket ever comes from this system. Every order
flagged at or above `RISK_THRESHOLD` is reviewed by a person before any action other than a proactive apology or
the automatic P01 credit (policy P12), and any compensation above INR 100 or any account action is approved by a
senior care executive.

## Monitoring and retraining

| signal | how it is measured | retraining trigger |
|---|---|---|
| refund rate | weekly share of delivered orders with a refund request (baseline 10.675%) | moves outside 8.5% to 13% for two weeks in a row |
| delivery delay distribution | weekly median and 90th percentile of delay_min, PSI against the training data | PSI above 0.2, or median delay shifts by more than 5 minutes |
| ticket category mix | weekly share of each of the six categories predicted by `classify_ticket` | any category share changes by more than 10 percentage points, or average routing confidence drops below 0.8 |
| live model quality | precision and recall at RISK_THRESHOLD on orders whose refund outcome is known (2-week lag) | recall below 0.35 or precision below 0.30 for two consecutive weeks |
| fairness gaps | Metro vs Tier-2 predicted-risky share, recall and precision | any absolute gap above 0.15 on at least 50 positives per group |
| policy handbook | hash of `data/raw/policies.md` and the out-of-scope refusal rate | any handbook edit -> re-embed the store and re-run `src/eval_rag.py` before release |

## Versioning

**Git** holds what people write and review as text: all code in `src/` and `app.py`, `requirements.txt`, the
generator, the prompt, the reports in `docs/`, `models/model_registry.md` and the small policy handbook. For this
coursework the small data files and model files are also committed so the grader can see everything in one place.
In production, **DVC** (or a similar data-and-model version control tool) would track the large or binary
artefacts: `data/raw/*.csv`, `data/processed/*`, `models/*.pkl` and `models/*.pt`, the embedding store, with only
small pointer files in Git and the content in a storage remote. A model cannot be reproduced from code alone
because its weights depend on the exact training rows (which orders, which labels, which duplicates and missing
values), the library versions and the random seeds; change the data version and the same code trains a different
model. The registry therefore records the training data file for each version, and DVC would pin the data hash.

## Responsible AI checklist

| item | status | evidence |
|---|---|---|
| Data representativeness | met (for synthetic data), with a caveat | `docs/eda_findings.md` (d) and `docs/data_audit.md`: all 10 cities, both tiers, all payment modes and weather present; refund rate preserved in the stratified split (`docs/modelling_report.md` §2). The data is synthetic, so representativeness of real customers is not established. |
| Missing data and outliers handled | met | `docs/data_audit.md` §2: median fills with reasons, 80 duplicates removed, 410 IQR outliers flagged not deleted |
| Bias evaluated on all groups | met for city tier | `docs/modelling_report.md` §8 and fairness notes: parity, recall and precision for Metro and Tier-2; other groups (payment mode, membership) not yet evaluated |
| Stability under cross-validation | met | `docs/modelling_report.md` §4: 5-fold CV mean and std for every model, train-vs-CV gaps; §5 tuning by CV |
| Explainability | met | `docs/modelling_report.md` §7: L1 coefficients, impurity and permutation importance; agent answers cite the policy ID and keep a Thought/Action/Observation trace (`docs/agent_report.md`) |
| Privacy | met | synthetic data only, no names, phones or payment details; no secrets in the repo; the API runs on localhost and memory lives only in the server process |
| Human oversight for high-risk decisions | met | Model card "Human oversight rule"; policy P12; the risk flag only triggers a human review |
| Continuous monitoring | met (plan) | "Monitoring and retraining" section above, with signals and triggers; not yet automated |
