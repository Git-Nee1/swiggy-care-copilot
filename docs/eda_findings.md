# EDA findings (Part A)

All numbers are computed on the 4,000 unique orders (raw values after removing the 80 duplicate rows, before any filling), by `python -m src.report_a`. Missing ratings are ignored in (a) and (b).

## (a) Five-number summary

| column | minimum | Q1 | median | Q3 | maximum | skewness |
|---|---|---|---|---|---|---|
| order_value_inr | 95 | 245.0 | 311.0 | 429.0 | 8874 | 12.594 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.065 |
| actual_delivery_min | 13 | 39.0 | 49.0 | 59.0 | 290 | 2.599 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 | -0.137 |

**Most skewed: order_value_inr** (skewness 12.59). Its median is INR 311 and Q3 INR 429, but the maximum is INR 8,874: a long right tail of high-spending customers and the eight injected values between INR 4,500 and 9,000 stretch the top far beyond the middle of the data.

## (b) Outliers by the 1.5 x IQR rule

| column | Q1 | Q3 | IQR | lower fence | upper fence | below | above | total outliers |
|---|---|---|---|---|---|---|---|---|
| order_value_inr | 245.0 | 429.0 | 184.00 | -31.00 | 705.00 | 0 | 410 | 410 |
| delivery_distance_km | 2.4 | 5.4 | 3.00 | -2.10 | 9.90 | 0 | 105 | 105 |
| actual_delivery_min | 39.0 | 59.0 | 20.00 | 9.00 | 89.00 | 0 | 105 | 105 |
| restaurant_rating | 3.7 | 4.4 | 0.70 | 2.65 | 5.45 | 12 | 0 | 12 |

order_value_inr has far more IQR outliers (410) than the 8 injected values, because the high-value customer type forms a genuine upper tail; these are flagged, not deleted (see data_audit.md).

## (c) Correlation of each numeric column with refund_requested (sorted by absolute value)

| column | Pearson correlation |
|---|---|
| actual_delivery_min | +0.3323 |
| restaurant_rating | -0.1226 |
| order_hour | +0.0784 |
| items_count | +0.0503 |
| avg_order_value_inr | +0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | +0.0161 |
| promised_eta_min | +0.0143 |
| customer_age | -0.0074 |
| order_value_inr | +0.0032 |

actual_delivery_min is by far the strongest linear signal (+0.332): late orders get refunded. restaurant_rating is next (-0.123): worse restaurants get more refunds. Everything else is close to zero linearly (some effects, such as large baskets or wallet payment, are threshold effects that a linear correlation understates).

## (d) Refund rate by group

### by city_tier

| city_tier   |   orders |   refunds |   refund_rate_pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

### by payment_mode

| payment_mode     |   orders |   refunds |   refund_rate_pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### by weather

| weather   |   orders |   refunds |   refund_rate_pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

Tier-2 orders are refunded more often than Metro orders (13.10% vs 10.05%), and rainy-weather orders more than clear-weather ones (14.68% vs 9.72%). Both add delivery delay in the data, which is the main refund driver. Payment modes differ less (10.06% for UPI to 12.10% for Cash on Delivery).

