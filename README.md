# Airbnb Amsterdam Pricing & Robust Value Recommender

This project predicts nightly prices for Airbnb listings in Amsterdam and builds a robust value-based recommender that combines price, review sentiment, and model risk.

## 1. Project overview

- Use Kaggle Airbnb Amsterdam data (6 CSVs + 1 GeoJSON) to model nightly prices.
- Engineer features from calendar, listing attributes, and review sentiment.
- Train a Gradient Boosting model and analyze **model risk** across price bands and neighbourhoods.
- Build both a **naive value score** and a **robust value score** that penalizes high model-uncertainty segments.
- Provide recommendation functions for finding good-value listings under a given budget.

## 2. Data

Source: Kaggle Airbnb Amsterdam dataset (calendar, listings, reviews, neighbourhoods).  
Place these files under `data/raw/`:

- `calendar.csv`
- `listings.csv`
- `listings_details.csv`
- `reviews.csv`
- `reviews_details.csv`
- `neighbourhoods.csv`
- `neighbourhoods.geojson`

See `data/README.md` for more details and a link to the Kaggle dataset.

## 3. Methodology

### 3.1 Feature engineering

- Aggregate `calendar.csv` to listing level:
  - `cal_n_available`, `cal_n_days`, `cal_mean_price`, `cal_median_price`.
- Compute review sentiment using VADER on `reviews_details.csv`:
  - Per listing: `sentiment_mean`, `sentiment_median`, `sentiment_n_reviews_scored`.
- Merge:
  - `listings_details.csv` + calendar aggregates + sentiment aggregates into `model_df`.
- Modeling columns:
  - **Target**: `target_price` (derived from `cal_mean_price`).
  - **Numerical features**: accommodates, minimum_nights, availability_365, calendar aggregates, sentiment metrics, review scores, host listing count.
  - **Categorical features**: neighbourhood, property_type, host_is_superhost, host_response_time.

### 3.2 Price model

- Model: scikit-learn `Pipeline` with:
  - `ColumnTransformer` (OneHotEncoder for categoricals, passthrough for numericals).
  - `GradientBoostingRegressor` as main model; Random Forest used for comparison.
- Evaluation:
  - Train/test split on `model_df`.
  - Metrics: Mean Absolute Error (MAE) and R².

### 3.3 Value score

- Compute `effective_price` as a robust nightly price combining calendar and listing price (with lower bound to avoid extreme low values).
- Compute `pricedelta = effective_price - predicted_price`.
- Normalize sentiment to `[0, 1]` and define a **value_score** that increases with sentiment and decreases with price, with a small bonus for undervalued listings (negative `pricedelta`).

### 3.4 Robustness / model risk

- Compute per-listing absolute error: `abs_error = |target_price - predicted_price|` in `model_df`.
- Build segment tables:
  - `segprice`: mean/median/count of `abs_error` per price band (Budget, Mid, Upper, Luxury).
  - `segneigh`: mean/median/count of `abs_error` per neighbourhood.
- Tag high-risk segments:
  - Price bands and neighbourhoods where mean error is above a chosen threshold.
- Construct **value_score_robust**:
  - Reduce the undervaluation bonus in high-risk segments so that the recommender is more conservative where the model is unreliable.

### 3.5 Recommender

- Naive recommender:
  - Filters by: entire home/apt, accommodates 1–4, reasonable price range, budget, minimum review rating and sentiment.
  - Ranks by `value_score`.
- Robust recommender:
  - Same filters but ranks by `value_score_robust`, avoiding high-risk segments.

## 4. Repository structure

```text
.
├─ notebooks/
│   └─ 01_airbnb_pricing_amsterdam.ipynb   # Full analysis & modeling workflow
├─ data/
│   ├─ raw/                                # Kaggle CSVs and GeoJSON (not tracked in git)
│   └─ README.md                           # Data description and Kaggle link
├─ src/
│   └─ utils.py                            # Reusable functions: loading, aggregation, modeling, scoring
├─ README.md
├─ requirements.txt
└─ .gitignore
