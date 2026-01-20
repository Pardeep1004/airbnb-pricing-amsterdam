import os
import pandas as pd
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

# ---------- Paths ----------

def get_data_path(filename: str) -> str:
    """Return full path for a file in data/raw."""
    return os.path.join("data", "raw", filename)


# ---------- Loading data ----------

def load_raw_data():
    """Load all Kaggle CSVs used in the project."""
    listings = pd.read_csv(get_data_path("listings_details.csv"))
    calendar = pd.read_csv(get_data_path("calendar.csv"))
    reviews = pd.read_csv(get_data_path("reviews.csv"))
    reviews_details = pd.read_csv(get_data_path("reviews_details.csv"))
    neighbourhoods = pd.read_csv(get_data_path("neighbourhoods.csv"))
    return {
        "listings": listings,
        "calendar": calendar,
        "reviews": reviews,
        "reviews_details": reviews_details,
        "neighbourhoods": neighbourhoods,
    }


# ---------- Sentiment ----------

def compute_sentiment_scores(reviews_details: pd.DataFrame) -> pd.DataFrame:
    """
    Compute VADER sentiment for review comments and aggregate per listing.
    Expects reviews_details with at least: listing_id, comments.
    """
    sia = SentimentIntensityAnalyzer()
    df = reviews_details.copy()
    df = df.dropna(subset=["comments"])

    df["sentiment_score"] = df["comments"].apply(
        lambda text: sia.polarity_scores(text)["compound"]
    )

    agg = (
        df.groupby("listing_id")["sentiment_score"]
        .agg(sentiment_mean="mean",
             sentiment_median="median",
             sentiment_n_reviews_scored="count")
        .reset_index()
    )
    return agg


# ---------- Calendar aggregation ----------

def aggregate_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate calendar.csv to listing-level price and availability features.
    Expects calendar with: listing_id, available, price (or similar).
    """
    df = calendar.copy()
    # Clean price if needed
    if "price" in df.columns and df["price"].dtype == object:
        df["price"] = (
            df["price"]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )

    df["is_available"] = (df["available"] == "t").astype(int)

    agg = (
        df.groupby("listing_id")
        .agg(
            cal_n_available=("is_available", "sum"),
            cal_n_days=("is_available", "count"),
            cal_mean_price=("price", "mean"),
            cal_median_price=("price", "median"),
        )
        .reset_index()
    )
    agg = agg.rename(columns={"listing_id": "id"})
    return agg


# ---------- Build model_df ----------

def build_model_df(listings: pd.DataFrame,
                   cal_agg: pd.DataFrame,
                   sent_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Merge listings with calendar and sentiment aggregates and select
    modeling columns. Returns model_df.
    """
    df = listings.merge(cal_agg, on="id", how="left").merge(
        sent_agg.rename(columns={"listing_id": "id"}), on="id", how="left"
    )

    df = df.rename(columns={"cal_mean_price": "target_price"})

    cols = [
        "id",
        "target_price",
        "accommodates",
        "minimum_nights",
        "availability_365",
        "cal_n_available",
        "cal_n_days",
        "sentiment_mean",
        "sentiment_n_reviews_scored",
        "review_scores_rating",
        "review_scores_location",
        "review_scores_value",
        "calculated_host_listings_count",
        "neighbourhood",
        "property_type",
        "host_is_superhost",
        "host_response_time",
    ]
    model_df = df[cols].dropna(subset=["target_price"])
    return model_df


# ---------- Model training ----------

def train_price_model(model_df: pd.DataFrame):
    """
    Train Gradient Boosting model on model_df and return pipeline + model_df with predictions.
    """
    feature_cols_num = [
        "accommodates",
        "minimum_nights",
        "availability_365",
        "cal_n_available",
        "cal_n_days",
        "sentiment_mean",
        "sentiment_n_reviews_scored",
        "review_scores_rating",
        "review_scores_location",
        "review_scores_value",
        "calculated_host_listings_count",
    ]
    feature_cols_cat = [
        "neighbourhood",
        "property_type",
        "host_is_superhost",
        "host_response_time",
    ]

    X = model_df[feature_cols_num + feature_cols_cat]
    y = model_df["target_price"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", feature_cols_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
        ]
    )

    gbr = GradientBoostingRegressor(random_state=42)
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", gbr)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe.fit(X_train, y_train)
    model_df["predicted_price"] = pipe.predict(X)

    return pipe, model_df


# ---------- Value score utilities ----------

def compute_value_scores(listings_with_pred: pd.DataFrame) -> pd.DataFrame:
    """
    Compute effective_price, pricedelta, value_score for listings with sentiment and predicted_price.
    """
    df = listings_with_pred.copy()

    df["effective_price"] = (
        df["cal_mean_price"].fillna(df["price"]).clip(lower=10)
    )

    df["pricedelta"] = df["effective_price"] - df["predicted_price"]

    sent = df["sentiment_mean"].clip(-1, 1)
    df["sentiment_norm"] = (sent + 1) / 2.0

    base = df["sentiment_norm"] * np.log1p(df["effective_price"])
    undervaluation_bonus = (-df["pricedelta"] / 50.0).clip(-1, 1)

    df["value_score"] = base * (1 + 0.5 * undervaluation_bonus)

    return df
