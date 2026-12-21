"""Part B tasks 2-9: split, baselines, ensembles, tuning, threshold, interpretation, fairness, versioning.

Run: python -m src.train   (writes models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md
and the modelling sections of docs/modelling_report.md)
"""
import datetime as dt
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import TARGET, to_model_matrix
from src.segments import CHOSEN_K, ORDERS_MODEL

RS = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
FP_COST, FN_COST = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
TUNE_SCORING = "average_precision"


def load_split():
    df = pd.read_csv(ORDERS_MODEL)
    X = to_model_matrix(df, CHOSEN_K)
    y = df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(X, y, df, test_size=0.2, stratify=y, random_state=RS)
    return X_tr, X_te, y_tr, y_te, df_te


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p)}


def cm_table(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return ("| | predicted 0 (no refund) | predicted 1 (refund) |\n|---|---|---|\n"
            f"| actual 0 (no refund) | {tn} (TN) | {fp} (FP) |\n| actual 1 (refund) | {fn} (FN) | {tp} (TP) |")


def base_models():
    return {
        "Logistic regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000, random_state=RS))]),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=RS,
                                 eval_metric="logloss", n_jobs=4),
    }


def fmt(x, n=4):
    return f"{x:.{n}f}"


def main():
    X_tr, X_te, y_tr, y_te, df_te = load_split()
    out = {}
    md = []
    md.append("## 2. Train/test split\n")
    md.append(f"80/20 split, `random_state=42`, stratified on `refund_requested`. Model matrix: "
              f"{X_tr.shape[1]} features (scaling happens later inside the model pipeline, fitted on train only).\n")
    md.append("| part | rows | refund = 0 | refund = 1 | refund rate % |\n|---|---|---|---|---|")
    for name, y in [("train", y_tr), ("test", y_te)]:
        md.append(f"| {name} | {len(y)} | {(y == 0).sum()} | {(y == 1).sum()} | {fmt(y.mean() * 100, 3)} |")
    md.append("\nThe segment column is one-hot encoded as "
              + ", ".join(f"`segment_{s}`" for s in range(CHOSEN_K)) + "; `distance_band` is ordinal-coded 0-3.\n")

    # ---- 3. baseline
    base_acc = accuracy_score(y_te, np.zeros(len(y_te), dtype=int))
    out["always_no_accuracy"] = base_acc
    md.append("## 3. Baseline and the right metric\n")
    md.append(f"A model that always predicts \"no refund\" scores **accuracy {fmt(base_acc)}** on the test set "
              f"while catching zero refunds (recall 0). Because only about 10.7 percent of orders are refunds, accuracy "
              f"is dominated by the majority class, so we judge models by precision, recall, F1 and ROC AUC on the "
              f"refund class instead.\n")

    # ---- 4. three models + CV
    models = base_models()
    rows, fitted, cv_auc = [], {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        fitted[name] = m
        p = m.predict_proba(X_te)[:, 1]
        met = metrics(y_te, p)
        cv = cross_val_score(clone(m), X_tr, y_tr, cv=CV, scoring="roc_auc", n_jobs=1)
        cv_auc[name] = cv.mean()
        tr_auc = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
        rows.append((name, met, cv.mean(), cv.std(), tr_auc))
        if name == "Logistic regression":
            md.append("### Logistic regression (standardised features, scaler fitted on train only)\n")
            md.append("Confusion matrix on the test set (threshold 0.5):\n")
            md.append(cm_table(y_te, (p >= 0.5).astype(int)))
            md.append(f"\nPrecision {fmt(met['precision'])}, recall {fmt(met['recall'])}, F1 {fmt(met['f1'])}, "
                      f"ROC AUC {fmt(met['roc_auc'])}.\n")
    md.append("## 4. Ensembles and cross-validation\n")
    md.append("Test metrics at threshold 0.5; CV = 5-fold stratified cross-validation (`shuffle=True, random_state=42`) "
              "on the training part, scoring ROC AUC. Train AUC is the model refitted on the whole training part and "
              "scored on that same data.\n")
    md.append("| model | test precision | test recall | test F1 | test ROC AUC | CV ROC AUC mean | CV ROC AUC std | train ROC AUC | train - CV gap |\n|---|---|---|---|---|---|---|---|---|")
    for name, met, cm, cs, tr in rows:
        md.append(f"| {name} | {fmt(met['precision'])} | {fmt(met['recall'])} | {fmt(met['f1'])} | {fmt(met['roc_auc'])} "
                  f"| {fmt(cm)} | {fmt(cs)} | {fmt(tr)} | {fmt(tr - cm)} |")
    md.append("")
    for name, met, cm, cs, tr in rows:
        gap = tr - cm
        verdict = ("no meaningful overfitting" if gap < 0.03 else
                   "mild overfitting" if gap < 0.10 else "strong overfitting (it memorises the training data)")
        md.append(f"- **{name}**: train AUC {fmt(tr)} vs CV AUC {fmt(cm)}, a gap of {fmt(gap)} -> {verdict}.")
    md.append("")
    out["base"] = {n: {"test": met, "cv_mean": cm, "cv_std": cs, "train_auc": tr} for n, met, cm, cs, tr in rows}

    # ---- 5. tuning
    rf_grid = {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 10], "max_features": ["sqrt", 0.5]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1), rf_grid,
                      scoring=TUNE_SCORING, cv=CV, n_jobs=1)
    gs.fit(X_tr, y_tr)
    xgb_dist = {"n_estimators": randint(100, 500), "max_depth": randint(2, 7), "learning_rate": uniform(0.01, 0.19),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 10)}
    N_ITER = 25
    rs = RandomizedSearchCV(XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=4), xgb_dist, n_iter=N_ITER,
                            scoring=TUNE_SCORING, cv=CV, random_state=RS, n_jobs=1)
    rs.fit(X_tr, y_tr)
    n_grid = len(gs.cv_results_["params"])
    tuned = {"Random forest (GridSearchCV)": gs, "XGBoost (RandomizedSearchCV)": rs}
    md.append("## 5. Tuning\n")
    md.append(f"Scoring metric for both searches: **`{TUNE_SCORING}`** (area under the precision-recall curve). With "
              "only 10.7 percent positives, ROC AUC can look good while the model still ranks many non-refund orders "
              "above refunds; average precision focuses on how well the refund class itself is ranked, which is what "
              "the care team acts on. Both searches use the same 5-fold stratified CV on the training part.\n")
    md.append(f"- GridSearchCV over the random forest evaluates **{n_grid} combinations** "
              f"(max_depth 3 values x min_samples_leaf 3 values x max_features 2 values) = {n_grid * 5} fits.")
    md.append(f"- RandomizedSearchCV over XGBoost evaluates **{N_ITER} combinations** (`n_iter={N_ITER}`, "
              f"`random_state=42`) = {N_ITER * 5} fits.\n")
    md.append("| tuned model | best_params_ | CV average precision | test precision | test recall | test F1 | test ROC AUC |\n|---|---|---|---|---|---|---|")
    tuned_res = {}
    for name, s in tuned.items():
        bp = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}
        met = metrics(y_te, s.best_estimator_.predict_proba(X_te)[:, 1])
        tuned_res[name] = (s.best_score_, met, bp)
        md.append(f"| {name} | `{json.dumps(bp)}` | {fmt(s.best_score_)} | {fmt(met['precision'])} | "
                  f"{fmt(met['recall'])} | {fmt(met['f1'])} | {fmt(met['roc_auc'])} |")
    champ_name = max(tuned_res, key=lambda n: tuned_res[n][0])
    champion = tuned[champ_name].best_estimator_
    md.append(f"\n**Champion: {champ_name}**, chosen because it has the higher cross-validated average precision "
              f"({fmt(tuned_res[champ_name][0])}). The choice was made on the CV score only; the test metrics above are "
              f"reported, not used for selection.\n")

    # ---- 6. threshold
    p_ch = champion.predict_proba(X_te)[:, 1]
    md.append("## 6. Decision threshold with a cost\n")
    md.append(f"Cost model: each false positive costs INR {FP_COST}, each false negative costs INR {FN_COST}. "
              "This table uses the test set, so the threshold is chosen on the test set; that is a stated limitation "
              "(a separate validation split or CV predictions would avoid it).\n")
    md.append("| threshold | TN | FP | FN | TP | precision | recall | F1 | cost (INR) |\n|---|---|---|---|---|---|---|---|---|")
    costs = {}
    for t in THRESHOLDS:
        pred = (p_ch >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        c = fp * FP_COST + fn * FN_COST
        costs[t] = c
        md.append(f"| {t} | {tn} | {fp} | {fn} | {tp} | {fmt(precision_score(y_te, pred, zero_division=0))} | "
                  f"{fmt(recall_score(y_te, pred))} | {fmt(f1_score(y_te, pred))} | {c:,} |")
    best_t = min(costs, key=lambda t: (costs[t], t))
    md.append(f"\nCheapest threshold: **{best_t}** (INR {costs[best_t]:,}). Recorded as `RISK_THRESHOLD = {best_t}` in "
              "`src/predict.py`. Because a missed refund costs 8 times a needless check, the cheapest threshold is "
              "below 0.5: flagging more orders is worth it.\n")
    _write_threshold(best_t)

    # ---- 7. regularization + importance
    md.append("## 7. Regularization and interpretation\n")
    l2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(penalty="l2", C=0.05, solver="liblinear",
                                                                             random_state=RS, max_iter=5000))]).fit(X_tr, y_tr)
    l1 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(penalty="l1", C=0.05, solver="liblinear",
                                                                             random_state=RS, max_iter=5000))]).fit(X_tr, y_tr)
    c2, c1 = l2["clf"].coef_[0], l1["clf"].coef_[0]
    removed = [f for f, c in zip(X_tr.columns, c1) if c == 0]
    md.append("Both fits use standardised features, `C=0.05` (same strength) and the `liblinear` solver, which "
              "supports L1 (the default `lbfgs` does not).\n")
    md.append(f"| penalty | coefficients exactly zero (of {len(c1)}) | test ROC AUC |\n|---|---|---|")
    md.append(f"| L2 | {(c2 == 0).sum()} | {fmt(roc_auc_score(y_te, l2.predict_proba(X_te)[:, 1]))} |")
    md.append(f"| L1 | {(c1 == 0).sum()} | {fmt(roc_auc_score(y_te, l1.predict_proba(X_te)[:, 1]))} |")
    md.append(f"\nFeatures L1 removes (coefficient = 0): {', '.join('`' + r + '`' for r in removed)}.\n")
    kept = sorted([(f, c) for f, c in zip(X_tr.columns, c1) if c != 0], key=lambda x: -abs(x[1]))
    md.append("Features L1 keeps, by absolute coefficient: " + ", ".join(f"`{f}` ({c:+.3f})" for f, c in kept) + ".\n")
    rf = fitted["Random forest"]
    md.append(f"Random forest (untuned, 300 trees) **out-of-bag score: {fmt(rf.oob_score_)}** (OOB accuracy).\n")
    imp = pd.Series(rf.feature_importances_, index=X_tr.columns).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=1)
    pimp = pd.Series(perm.importances_mean, index=X_tr.columns)
    pstd = pd.Series(perm.importances_std, index=X_tr.columns)
    md.append("| rank | feature | impurity importance | permutation importance (test ROC AUC drop, mean of 10) | std |\n|---|---|---|---|---|")
    noise = []
    for i, (f, v) in enumerate(imp.items(), 1):
        md.append(f"| {i} | `{f}` | {fmt(v)} | {fmt(pimp[f])} | {fmt(pstd[f])} |")
        if pimp[f] <= pstd[f] or pimp[f] < 0.002:
            noise.append(f)
    md.append(f"\nTop-10 features with no real signal under permutation (mean drop below 0.002 or within one std of zero): "
              f"{', '.join('`' + n + '`' for n in noise) if noise else 'none'}.\n")
    out["rf_top10"] = list(imp.index)
    out["perm_noise"] = noise

    # ---- 8. fairness
    md.append("## 8. Fairness check (champion at RISK_THRESHOLD)\n")
    pred = (p_ch >= best_t).astype(int)
    md.append("| group | test orders | positives | predicted risky share | recall | precision |\n|---|---|---|---|---|---|")
    fair = {}
    for g in ["Metro", "Tier-2"]:
        mask = (df_te["city_tier_Metro"] == 1).values if g == "Metro" else (df_te["city_tier_Tier-2"] == 1).values
        yt, yp = y_te.values[mask], pred[mask]
        fair[g] = (mask.sum(), yt.sum(), yp.mean(), recall_score(yt, yp), precision_score(yt, yp, zero_division=0))
        md.append(f"| {g} | {mask.sum()} | {yt.sum()} | {fmt(yp.mean())} | {fmt(fair[g][3])} | {fmt(fair[g][4])} |")
    gaps = {k: abs(fair["Metro"][i] - fair["Tier-2"][i]) for k, i in [("dp", 2), ("recall", 3), ("precision", 4)]}
    md.append(f"\nAbsolute gaps: demographic parity (predicted-risky share) **{fmt(gaps['dp'])}**, "
              f"recall **{fmt(gaps['recall'])}**, precision **{fmt(gaps['precision'])}**.\n")
    out["fairness"] = {"groups": fair, "gaps": gaps}

    # ---- 9. versioning
    v1_name = max(cv_auc, key=cv_auc.get)
    v1 = fitted[v1_name]
    os.makedirs("models", exist_ok=True)
    joblib.dump(v1, os.path.join("models", "model_v1.pkl"))
    joblib.dump(champion, os.path.join("models", "model_v2.pkl"))
    m1 = metrics(y_te, v1.predict_proba(X_te)[:, 1])
    m2 = metrics(y_te, p_ch)
    m2t = metrics(y_te, p_ch, best_t)
    today = dt.date.today().isoformat()
    def hp(m):
        est = m[-1] if isinstance(m, Pipeline) else m
        keys = ["n_estimators", "max_depth", "learning_rate", "min_samples_leaf", "max_features", "subsample",
                "colsample_bytree", "min_child_weight", "C", "penalty"]
        prm = est.get_params()
        return ", ".join(f"{k}={round(prm[k], 4) if isinstance(prm[k], float) else prm[k]}" for k in keys if k in prm)
    reg = ["# Model registry\n",
           "| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | test F1 (RISK_THRESHOLD) | date |",
           "|---|---|---|---|---|---|---|---|---|",
           f"| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | {v1_name} (untuned baseline, best CV ROC AUC of the three) | {hp(v1)} | {fmt(m1['roc_auc'])} | {fmt(m1['f1'])} | n/a | {today} |",
           f"| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | {champ_name} (champion) | {hp(champion)} | {fmt(m2['roc_auc'])} | {fmt(m2['f1'])} | {fmt(m2t['f1'])} at {best_t} | {today} |",
           "\nSegmenter: models/segmenter.pkl (StandardScaler + KMeans, K=3, random_state=42), fitted on data/processed/orders_features.csv customers."]
    open(os.path.join("models", "model_registry.md"), "w").write("\n".join(reg) + "\n")
    md.append("## 9. Versioning\n")
    md.append(f"- `models/model_v1.pkl`: {v1_name}, the untuned baseline with the best CV ROC AUC "
              f"(test ROC AUC {fmt(m1['roc_auc'])}, F1 {fmt(m1['f1'])}).")
    md.append(f"- `models/model_v2.pkl`: {champ_name} champion (test ROC AUC {fmt(m2['roc_auc'])}, F1 {fmt(m2['f1'])} at 0.5, "
              f"{fmt(m2t['f1'])} at RISK_THRESHOLD {best_t}).")
    md.append("- Full table in `models/model_registry.md`; `load_model(\"v1\")` and `load_model(\"v2\")` in `src/predict.py` load them.\n")
    out.update({"champion": champ_name, "threshold": best_t, "costs": costs, "v1": v1_name,
                "v2_test": m2, "v2_test_thr": m2t, "v1_test": m1, "tuned": {k: v[0] for k, v in tuned_res.items()}})
    os.makedirs("docs", exist_ok=True)
    open(os.path.join("docs", "_modelling_generated.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join("models", "train_summary.json"), "w"), indent=2, default=float)
    print("\n".join(md))


def _write_threshold(t):
    path = os.path.join("src", "predict.py")
    src = open(path).read()
    src = re.sub(r"^RISK_THRESHOLD = .*$", f"RISK_THRESHOLD = {t}", src, flags=re.M)
    open(path, "w").write(src)


if __name__ == "__main__":
    main()
