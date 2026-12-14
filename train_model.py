import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "youtube_cleaned.csv"
MODEL_PATH = PROJECT_DIR / "best_youtube_model_demo.pkl"

NUMERIC_FEATURES = [
    "title_length",
    "title_word_count",
    "uppercase_ratio",
    "tag_count",
    "publish_hour",
    "publish_day_num",
    "is_weekend",
    "days_to_trend",
]
BOOLEAN_FEATURES = [
    "has_tags",
    "comments_disabled",
    "ratings_disabled",
    "video_error_or_removed",
]
CATEGORICAL_FEATURES = ["category_id", "publish_country", "published_day_of_week"]
FEATURES = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES


def main() -> None:
    data = pd.read_csv(DATA_PATH, usecols=FEATURES + ["log_views"])
    features = data[FEATURES].copy()
    for column in BOOLEAN_FEATURES:
        features[column] = features[column].astype(int)
    features["category_id"] = features["category_id"].astype(str)
    target = pd.to_numeric(data["log_views"], errors="coerce")
    valid = target.notna() & target.ge(0)
    features = features.loc[valid]
    target = target.loc[valid]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=42
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bool", "passthrough", BOOLEAN_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                XGBRegressor(
                    n_estimators=200,
                    max_depth=14,
                    learning_rate=0.2,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    print(f"Holdout RMSE: {rmse:.4f}")
    print(f"Holdout MAE: {mean_absolute_error(y_test, predictions):.4f}")
    print(f"Holdout R2: {r2_score(y_test, predictions):.4f}")

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(pipeline, model_file)
    print(f"Saved compatible demo model to {MODEL_PATH.name}")


if __name__ == "__main__":
    main()