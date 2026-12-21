# Data audit (Part A)

Environment of the run: Python 3.13.18, NumPy 2.5.5, pandas 3.1.2. The counts below match the reference table in the brief.

## 1. Raw orders: `audit_orders(read_orders('data/raw/orders.csv'))`

- **Shape:** 4,080 rows x 21 columns
- **Fully duplicated rows:** 80 (so 4,000 unique orders, 1,048 distinct customers)
- **Target:** 427 of 4,000 unique orders have refund_requested = 1 (10.675 percent)

### Data type and missing values per column

| column | dtype | missing (raw file) | missing (after removing duplicates) |
|---|---|---|---|
| order_id | str | 0 | 0 |
| customer_id | str | 0 | 0 |
| order_date | str | 0 | 0 |
| order_hour | int64 | 0 | 0 |
| city | str | 0 | 0 |
| city_tier | str | 0 | 0 |
| cuisine_category | str | 0 | 0 |
| membership_level | str | 0 | 0 |
| payment_mode | str | 0 | 0 |
| weather | str | 0 | 0 |
| items_count | int64 | 0 | 0 |
| order_value_inr | int64 | 0 | 0 |
| delivery_distance_km | float64 | 0 | 0 |
| promised_eta_min | int64 | 0 | 0 |
| actual_delivery_min | int64 | 0 | 0 |
| restaurant_rating | float64 | 169 | 165 |
| customer_age | float64 | 195 | 189 |
| customer_tenure_days | int64 | 0 | 0 |
| orders_last_90d | int64 | 0 | 0 |
| avg_order_value_inr | int64 | 0 | 0 |
| refund_requested | int64 | 0 | 0 |

### `df.describe()` of the numeric columns (raw file)

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |     4080     |      4080     |          4080     |               4080     |           4080     |              4080     |            3911     |       3885     |               4080     |          4080     |              4080     |           4080     |
| mean  |       17.283 |         3.589 |           397.344 |                  4.132 |             36.512 |                50.958 |               4.084 |         40.798 |                557.574 |            10.913 |               370.72  |              0.107 |
| std   |        3.78  |         1.584 |           370.4   |                  2.369 |              9.917 |                18.84  |               0.492 |         13.889 |                293.422 |             5.775 |               184.174 |              0.309 |
| min   |       10     |         1     |            95     |                  0.4   |             15     |                13     |               2.5   |         18     |                  3     |             1     |               156     |              0     |
| 25%   |       14     |         2     |           244.75  |                  2.4   |             29     |                39     |               3.7   |         28     |                417.75  |             5     |               262     |              0     |
| 50%   |       18     |         3     |           312     |                  3.7   |             35     |                49     |               4.1   |         41     |                588     |            13     |               298.5   |              0     |
| 75%   |       20     |         5     |           430     |                  5.4   |             42     |                59     |               4.4   |         53     |                755     |            15     |               355     |              0     |
| max   |       23     |         9     |          8874     |                 14     |             80     |               290     |               5     |         65     |               1309     |            22     |               963     |              1     |

## 2. Cleaning choices (`src/data.py: clean_orders`)

1. **Duplicates.** `drop_duplicates(keep='first')` removes the 80 exact duplicate rows. They are copies of real orders (same order_id and every field), so keeping them would double-count those orders in every rate and give them twice the weight in training.
2. **Dates.** `order_date` is text in DD-MM-YYYY form. It is parsed with the explicit format `%d-%m-%Y`, so a date like 03-04-2026 is read as 3 April, never as 4 March.
3. **restaurant_rating (165 missing after de-duplication) -> filled with the median, 4.1.** Ratings are bounded (2.5 to 5.0) and slightly left-skewed (skew -0.137); the median is a value that actually occurs on the 0.1 rating scale, is not pulled by the low tail, and about 4 percent missing is small enough that a single central value barely changes the distribution.
4. **customer_age (189 missing after de-duplication) -> filled with the median, 41.0.** Age is roughly uniform between 18 and 65 (skew -0.009); the median is robust, is a whole number of years like the rest of the column, and does not invent a new age group. Age is also nearly uncorrelated with the target, so a simple fill is enough.
5. **Outliers in order_value_inr are flagged, not deleted.** The 1.5 x IQR rule gives fences INR -31.0 and INR 705.0; 410 orders lie above the upper fence and are marked `is_high_value_order = True`. Only 8 of these are the injected extreme values (INR 4,500 to 9,000); the rest are genuine orders from high-spending customers (the generator gives one customer type an average basket of about INR 750). Deleting them would remove about 10 percent of the data and would bias the model against exactly the expensive orders whose refunds cost the most. Flagging keeps the rows and lets the model use the flag as a feature.

Result: `clean_orders` returns **4,000 rows, 0 missing values, unique order_id**, saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering choices (`src/features.py: build_features`)

- **distance_band edges (km):** [0, 2, 4, 7] and open-ended above 7, labels ['very_near', 'near', 'medium', 'far'], intervals closed on the left: [0, 2) very_near, [2, 4) near, [4, 7) medium, [7, inf) far. The data range is 0.4 to 14.0 km, so every row lands in a band (missing after binning: 0). Counts: very_near 676, near 1483, medium 1361, far 480.
- **membership_level_code:** explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which tells a model that Silver is 'more' than Gold and puts Gold in the middle. The level is ordinal (it is set by orders in the last 90 days), so the codes must rise with the level for linear models and splits to use that order correctly.
- **One-hot columns** for city_tier, cuisine_category, payment_mode and weather use a fixed list of categories, so a single order (Part F) produces exactly the same columns as the full table.
- **Derived columns:** delay_min = actual_delivery_min - promised_eta_min, delay_ratio = delay_min / promised_eta_min, value_per_item = order_value_inr / items_count; date features order_month, order_dayofweek (Monday = 0), is_weekend (Saturday or Sunday).
- **No scaling in build_features.** Scaling learns a mean and standard deviation. If it were done here, on all 4,000 rows, the test orders would influence the statistics used to transform the training data, a small leak that makes test scores look better than they would be on new data. Part B fits the scaler inside a Pipeline on the training part only, so the test set stays unseen.
- **Known simplification.** The cleaning statistics (the medians used for filling, the IQR fences) and the customer segmentation in Part B are computed on all 4,000 rows by design, before the train/test split. They use only feature columns, never the target, but strictly they are a mild form of leakage; a production pipeline would learn them on the training part only.

`build_features` output: 4,000 rows x 37 columns, saved to `data/processed/orders_features.csv`. Columns: `order_id`, `customer_id`, `order_month`, `order_dayofweek`, `is_weekend`, `order_hour`, `items_count`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `restaurant_rating`, `customer_age`, `customer_tenure_days`, `orders_last_90d`, `avg_order_value_inr`, `is_high_value_order`, `delay_min`, `delay_ratio`, `value_per_item`, `distance_band`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast_Food`, `cuisine_category_North_Indian`, `cuisine_category_South_Indian`, `payment_mode_Card`, `payment_mode_Cash_on_Delivery`, `payment_mode_UPI`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `refund_requested`.
