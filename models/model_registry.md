# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | test F1 (RISK_THRESHOLD) | date |
|---|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | Logistic regression (untuned baseline, best CV ROC AUC of the three) | C=1.0, penalty=l2 | 0.7891 | 0.3429 | n/a | 2026-12-21 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified train, random_state=42) | Random forest (GridSearchCV) (champion) | n_estimators=300, max_depth=4, min_samples_leaf=10, max_features=0.5 | 0.7895 | 0.3000 | 0.4246 at 0.2 | 2026-12-21 |

Segmenter: models/segmenter.pkl (StandardScaler + KMeans, K=3, random_state=42), fitted on data/processed/orders_features.csv customers.
