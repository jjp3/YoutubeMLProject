# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Co-Pilot
# Prompt: "I need an Interactive input interface with sliders and drop-down menus allowing users 
# to input metadata attributes (title length, tag counts, video duration, publish day/time) and 
# receive real-time engagement predictions. The interactive UI will be constructed in Python using
# Streamlit and hosted on Streamlit Community Cloud (with a local instance backed up for demonstration).”"
# Usage: Create the interactive UI for the Youtube Machine Learning project
# -------------------------------------------------------------------------

import pickle
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "best_youtube_model_demo.pkl"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_NUMBERS = {day: number for number, day in enumerate(DAYS)}
DEFAULT_CATEGORY_ID = "24"
XGB_FEATURES = [
    "title_length",
    "title_word_count",
    "uppercase_ratio",
    "tag_count",
    "publish_hour",
    "publish_day_num",
    "is_weekend",
    "days_to_trend",
    "has_tags",
    "comments_disabled",
    "ratings_disabled",
    "video_error_or_removed",
    "category_id",
    "publish_country",
    "published_day_of_week",
]
st.set_page_config(page_title="YouTube Engagement Estimator", page_icon="▶", layout="wide")
st.markdown(
    """
    <style>
        [data-testid="stAppViewContainer"] { background: #f4f6f7; color: #172326; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #dfe4e6; color: #172326; }
        .block-container { max-width: 1180px; padding-top: 2rem; }
        h1 { color: #101819 !important; font-weight: 750; }
        h2, h3 { color: #172326 !important; }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] p,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMetricLabel"] p { color: #172326 !important; }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dfe4e6;
            border-top: 3px solid #e62117;
            padding: 1rem 1.1rem;
        }
        [data-testid="stMetricValue"] {
            color: #172326 !important;
            font-size: 1.8rem !important;
            white-space: nowrap;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the saved XGBoost model...")
def load_predictor() -> object:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH.name}. Keep it beside app.py."
        )

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


st.title("YouTube Engagement Estimator")
st.caption("Engagement estimate from the saved tuned XGBoost model.")

try:
    xgb_model = load_predictor()
except (FileNotFoundError, ValueError, KeyError, AttributeError) as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.header("Video metadata")
    title_length = st.slider(
        "Title length (characters)",
        0,
        250,
        55,
        help="Count every character, including spaces and punctuation. This is one of the model inputs.",
    )
    title_word_count = st.slider(
        "Title word count",
        0,
        60,
        9,
        help="Approximate number of words in the title. The saved model uses this separately from character length.",
    )
    uppercase_percent = st.slider(
        "Uppercase letters (%)",
        0,
        100,
        16,
        help="Approximate share of title characters that are uppercase letters, from 0% to 100%.",
    )
    tag_count = st.slider(
        "Number of tags",
        0,
        100,
        15,
        help="Enter the number of tags separated by vertical bars in the source data. This is a model input.",
    )
    days_to_trend = st.slider(
        "Days from publish to trend",
        0,
        30,
        3,
        help="The saved model uses the time between publication and the trending snapshot. The training-data median is 3 days.",
    )
    publish_day = st.selectbox(
        "Publish day",
        DAYS,
        index=2,
        help="Choose the weekday the video is published. The model uses the weekday from historical records.",
    )
    publish_hour = st.selectbox(
        "Publish time",
        range(24),
        index=15,
        format_func=lambda hour: time(hour=hour).strftime("%I:%M %p").lstrip("0"),
        help="Select the hour of day when the video is published.",
    )
    country_options = xgb_model.named_steps["preprocessor"].named_transformers_["cat"].categories_[1].tolist()
    country_default = country_options.index("US") if "US" in country_options else 0
    publish_country = st.selectbox(
        "Publish country",
        country_options,
        index=country_default,
        help="Choose a country represented in the training data.",
    )

try:
    is_weekend = publish_day in ("Saturday", "Sunday")
    xgb_input = pd.DataFrame(
        [
            {
                "title_length": title_length,
                "title_word_count": title_word_count,
                "uppercase_ratio": uppercase_percent / 100,
                "tag_count": tag_count,
                "publish_hour": publish_hour,
                "publish_day_num": DAY_NUMBERS[publish_day],
                "is_weekend": int(is_weekend),
                "days_to_trend": days_to_trend,
                "has_tags": int(tag_count > 0),
                "comments_disabled": 0,
                "ratings_disabled": 0,
                "video_error_or_removed": 0,
                "category_id": DEFAULT_CATEGORY_ID,
                "publish_country": publish_country,
                "published_day_of_week": publish_day,
            }
        ],
        columns=XGB_FEATURES,
    )
    xgb_log_views = float(xgb_model.predict(xgb_input)[0])
    estimated_views = max(0, int(round(np.expm1(xgb_log_views))))

    st.subheader("Estimated views")
    st.caption(
        "Approximate view count from historical trending-video records, not a probability or guaranteed result."
    )
    st.metric(
        "Views",
        f"{estimated_views:,}",
        help="Predicted view count from the saved tuned XGBoost pipeline. Its log-scale output is converted back to a count.",
    )
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(str(error))