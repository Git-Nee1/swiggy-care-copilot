# Modelling report (Part B)

Every table in this file is printed by the code: section 1 by `python -m src.segments` (re-run inside `python -m src.report_b`), sections 2 to 9 by `python -m src.train`.

## 1. Customer segments (`src/segments.py`)

Customer table: 1,048 rows (one per customer_id) with orders_last_90d, avg_order_value_inr and customer_tenure_days, standardised with StandardScaler; K-Means with `random_state=42`, `n_init=10`.

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

**Choice: K = 3.** The silhouette score peaks at K = 3 (0.7), clearly above every other K, so the clusters are best separated there. The inertia curve shows the elbow at the same place: going from K = 2 to K = 3 cuts inertia from 1473.63 to 465.91, while every later step gains far less. Both measures agree, and three groups are easy for a care team to act on.

### Segment profile

|   segment | name                        |   customers |   orders |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   order_refund_rate_pct |
|----------:|:----------------------------|------------:|---------:|-----------------------:|---------------------------:|----------------------------:|------------------------:|
|         0 | New low-frequency users     |         366 |      675 |                   2.22 |                     325.95 |                       60.99 |                   11.41 |
|         1 | Loyal frequent diners       |         412 |     2605 |                  14    |                     278.58 |                      704.57 |                    9.9  |
|         2 | Premium occasional spenders |         270 |      720 |                   5.12 |                     740    |                      510.99 |                   12.78 |

Names: **Loyal frequent diners** order about 14 times in 90 days with a modest basket and long tenure; **Premium occasional spenders** order about 5 times with baskets near INR 740; **New low-frequency users** joined about two months ago and order about twice in 90 days. Files: `data/processed/orders_model.csv` (orders with segment), `data/processed/customer_segments.csv` (customer_id, segment), `models/segmenter.pkl` (scaler + K-Means, used to assign a segment to an unseen customer).

## 2. Train/test split

80/20 split, `random_state=42`, stratified on `refund_requested`. Model matrix: 37 features (scaling happens later inside the model pipeline, fitted on train only).

| part | rows | refund = 0 | refund = 1 | refund rate % |
|---|---|---|---|---|
| train | 3200 | 2858 | 342 | 10.688 |
| test | 800 | 715 | 85 | 10.625 |

The segment column is one-hot encoded as `segment_0`, `segment_1`, `segment_2`; `distance_band` is ordinal-coded 0-3.

## 3. Baseline and the right metric

A model that always predicts "no refund" scores **accuracy 0.8938** on the test set while catching zero refunds (recall 0). Because only about 10.7 percent of orders are refunds, accuracy is dominated by the majority class, so we judge models by precision, recall, F1 and ROC AUC on the refund class instead.

### Logistic regression (standardised features, scaler fitted on train only)

Confusion matrix on the test set (threshold 0.5):

| | predicted 0 (no refund) | predicted 1 (refund) |
|---|---|---|
| actual 0 (no refund) | 713 (TN) | 2 (FP) |
| actual 1 (refund) | 67 (FN) | 18 (TP) |

Precision 0.9000, recall 0.2118, F1 0.3429, ROC AUC 0.7891.

## 4. Ensembles and cross-validation

Test metrics at threshold 0.5; CV = 5-fold stratified cross-validation (`shuffle=True, random_state=42`) on the training part, scoring ROC AUC. Train AUC is the model refitted on the whole training part and scored on that same data.

| model | test precision | test recall | test F1 | test ROC AUC | CV ROC AUC mean | CV ROC AUC std | train ROC AUC | train - CV gap |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.9000 | 0.2118 | 0.3429 | 0.7891 | 0.7628 | 0.0258 | 0.7870 | 0.0242 |
| Random forest | 0.9412 | 0.1882 | 0.3137 | 0.7370 | 0.7378 | 0.0156 | 1.0000 | 0.2622 |
| XGBoost | 0.7273 | 0.1882 | 0.2991 | 0.7112 | 0.7160 | 0.0183 | 1.0000 | 0.2840 |

- **Logistic regression**: train AUC 0.7870 vs CV AUC 0.7628, a gap of 0.0242 -> no meaningful overfitting.
- **Random forest**: train AUC 1.0000 vs CV AUC 0.7378, a gap of 0.2622 -> strong overfitting (it memorises the training data).
- **XGBoost**: train AUC 1.0000 vs CV AUC 0.7160, a gap of 0.2840 -> strong overfitting (it memorises the training data).

## 5. Tuning

Scoring metric for both searches: **`average_precision`** (area under the precision-recall curve). With only 10.7 percent positives, ROC AUC can look good while the model still ranks many non-refund orders above refunds; average precision focuses on how well the refund class itself is ranked, which is what the care team acts on. Both searches use the same 5-fold stratified CV on the training part.

- GridSearchCV over the random forest evaluates **18 combinations** (max_depth 3 values x min_samples_leaf 3 values x max_features 2 values) = 90 fits.
- RandomizedSearchCV over XGBoost evaluates **25 combinations** (`n_iter=25`, `random_state=42`) = 125 fits.

| tuned model | best_params_ | CV average precision | test precision | test recall | test F1 | test ROC AUC |
|---|---|---|---|---|---|---|
| Random forest (GridSearchCV) | `{"max_depth": 4, "max_features": 0.5, "min_samples_leaf": 10}` | 0.4047 | 1.0000 | 0.1765 | 0.3000 | 0.7895 |
| XGBoost (RandomizedSearchCV) | `{"colsample_bytree": 0.837, "learning_rate": 0.0188, "max_depth": 4, "min_child_weight": 7, "n_estimators": 120, "subsample": 0.7802}` | 0.4035 | 1.0000 | 0.2118 | 0.3495 | 0.7831 |

**Champion: Random forest (GridSearchCV)**, chosen because it has the higher cross-validated average precision (0.4047). The choice was made on the CV score only; the test metrics above are reported, not used for selection.

## 6. Decision threshold with a cost

Cost model: each false positive costs INR 15, each false negative costs INR 120. This table uses the test set, so the threshold is chosen on the test set; that is a stated limitation (a separate validation split or CV predictions would avoid it).

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 659 | 56 | 47 | 38 | 0.4043 | 0.4471 | 0.4246 | 6,480 |
| 0.3 | 707 | 8 | 62 | 23 | 0.7419 | 0.2706 | 0.3966 | 7,560 |
| 0.4 | 713 | 2 | 67 | 18 | 0.9000 | 0.2118 | 0.3429 | 8,070 |
| 0.5 | 715 | 0 | 70 | 15 | 1.0000 | 0.1765 | 0.3000 | 8,400 |

Cheapest threshold: **0.2** (INR 6,480). Recorded as `RISK_THRESHOLD = 0.2` in `src/predict.py`. Because a missed refund costs 8 times a needless check, the cheapest threshold is below 0.5: flagging more orders is worth it.

## 7. Regularization and interpretation

Both fits use standardised features, `C=0.05` (same strength) and the `liblinear` solver, which supports L1 (the default `lbfgs` does not).

| penalty | coefficients exactly zero (of 37) | test ROC AUC |
|---|---|---|
| L2 | 0 | 0.7942 |
| L1 | 31 | 0.7965 |

Features L1 removes (coefficient = 0): `order_month`, `order_dayofweek`, `is_weekend`, `order_hour`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `avg_order_value_inr`, `is_high_value_order`, `delay_ratio`, `value_per_item`, `distance_band`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast_Food`, `cuisine_category_North_Indian`, `cuisine_category_South_Indian`, `payment_mode_Card`, `payment_mode_Cash_on_Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_0`, `segment_1`, `segment_2`.

Features L1 keeps, by absolute coefficient: `delay_min` (+0.898), `restaurant_rating` (-0.347), `payment_mode_UPI` (-0.083), `items_count` (+0.077), `actual_delivery_min` (+0.041), `orders_last_90d` (-0.040).

Random forest (untuned, 300 trees) **out-of-bag score: 0.9031** (OOB accuracy).

| rank | feature | impurity importance | permutation importance (test ROC AUC drop, mean of 10) | std |
|---|---|---|---|---|
| 1 | `delay_ratio` | 0.1095 | 0.0382 | 0.0151 |
| 2 | `delay_min` | 0.1010 | 0.0326 | 0.0156 |
| 3 | `actual_delivery_min` | 0.0900 | 0.0079 | 0.0093 |
| 4 | `value_per_item` | 0.0548 | -0.0061 | 0.0078 |
| 5 | `avg_order_value_inr` | 0.0547 | -0.0064 | 0.0060 |
| 6 | `order_value_inr` | 0.0533 | 0.0003 | 0.0069 |
| 7 | `restaurant_rating` | 0.0531 | 0.0176 | 0.0084 |
| 8 | `delivery_distance_km` | 0.0526 | -0.0044 | 0.0082 |
| 9 | `customer_tenure_days` | 0.0510 | 0.0047 | 0.0033 |
| 10 | `promised_eta_min` | 0.0458 | -0.0055 | 0.0087 |

Top-10 features with no real signal under permutation (mean drop below 0.002 or within one std of zero): `actual_delivery_min`, `value_per_item`, `avg_order_value_inr`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`.

## 8. Fairness check (champion at RISK_THRESHOLD)

| group | test orders | positives | predicted risky share | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.1025 | 0.4328 | 0.4462 |
| Tier-2 | 166 | 18 | 0.1747 | 0.5000 | 0.3103 |

Absolute gaps: demographic parity (predicted-risky share) **0.0722**, recall **0.0672**, precision **0.1358**.

## 9. Versioning

- `models/model_v1.pkl`: Logistic regression, the untuned baseline with the best CV ROC AUC (test ROC AUC 0.7891, F1 0.3429).
- `models/model_v2.pkl`: Random forest (GridSearchCV) champion (test ROC AUC 0.7895, F1 0.3000 at 0.5, 0.4246 at RISK_THRESHOLD 0.2).
- Full table in `models/model_registry.md`; `load_model("v1")` and `load_model("v2")` in `src/predict.py` load them.


### Do the top features make business sense?

Yes for the leaders: delay_ratio, delay_min and restaurant_rating say that late orders from weaker restaurants get refunded, which is exactly how care complaints arise. The value and distance columns rank high on impurity only because they are continuous with many split points; permutation importance shows they add nothing on unseen orders, and actual_delivery_min adds little once delay_min is known.

### Are the fairness gaps acceptable?

- Test sizes: Metro 634.0 orders with 67.0 positives; Tier-2 166.0 orders with 18.0 positives. With only 18.0 Tier-2 positives one order moves Tier-2 recall by about 0.056, so every gap is indicative only.
- **Demographic parity gap 0.0722: acceptable.** Tier-2 orders are flagged more often, but Tier-2 orders really are refunded more (13.1% vs 10.1% in the EDA) because they are delivered later; flagging follows the true risk, not the city label.
- **Recall gap 0.0672: acceptable.** Refunds in both groups are caught at a similar rate (the difference is about one Tier-2 order).
- **Precision gap 0.1358: borderline.** More Tier-2 flags are false alarms, which costs Tier-2 customers extra proactive checks. A flag only triggers a check, never a refusal, so we accept it for now.
- **Mitigation if it were not acceptable:** choose a separate threshold per city tier on validation data (post-processing for equal precision), or re-weight Tier-2 training orders, then re-check all three gaps on a larger test sample.

