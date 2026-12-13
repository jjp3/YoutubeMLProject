from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "youtube.csv"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_NUMBERS = {day: number for number, day in enumerate(DAYS)}
FEATURES = ["title_length", "tag_count", "publish_hour", "publish_day_num"]
TARGETS = {
    "Views": "views",
    "Likes": "likes",
    "Comments": "comment_count",
}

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


@st.cache_resource(show_spinner="Learning from the project dataset...")
def load_models() -> dict[str, object]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH.name}. Keep youtube.csv beside app.py."
        )

    data = pd.read_csv(
        DATA_PATH,
        usecols=["title", "tags", "time_frame", "published_day_of_week", *TARGETS.values()],
    )
    data["title_length"] = data["title"].fillna("").astype(str).str.len()

    tags = data["tags"].fillna("").astype(str).str.strip()
    data["tag_count"] = (tags.str.count(r"\|") + 1).where(
        tags.ne("") & tags.str.lower().ne("[none]"), 0
    )
    data["publish_hour"] = pd.to_numeric(
        data["time_frame"].astype(str).str.split(":").str[0], errors="coerce"
    )
    data["publish_day_num"] = data["published_day_of_week"].map(DAY_NUMBERS)

    usable = data.dropna(subset=FEATURES).copy()
    features = usable[FEATURES].astype(float)
    models = {}
    for label, target in TARGETS.items():
        values = pd.to_numeric(usable[target], errors="coerce")
        valid = values.notna() & values.ge(0)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(features.loc[valid], np.log1p(values.loc[valid]))
        models[label] = model
    return models


st.title("YouTube Engagement Estimator")
st.caption("Metadata-based estimates, learned from the project's trending-video dataset.")

with st.sidebar:
    st.header("Video metadata")
    title_length = st.slider(
        "Title length (characters)",
        0,
        250,
        55,
        help="Count every character, including spaces and punctuation. This is one of the model inputs.",
    )
    tag_count = st.slider(
        "Number of tags",
        0,
        100,
        15,
        help="Enter the number of tags separated by vertical bars in the source data. This is a model input.",
    )
    duration_minutes = st.slider(
        "Video duration (minutes)",
        1,
        240,
        10,
        help="For reference only. The project dataset has no duration column, so this value does not affect predictions.",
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
        help="Choose the hour of publication. The selected time is used as an hour-of-day model input.",
    )

st.info(
    f"Duration: {duration_minutes} min. This is informational only; the available dataset has no duration field, "
    "so changing it will not change the estimates."
)

try:
    models = load_models()
    input_features = pd.DataFrame(
        [
            {
                "title_length": title_length,
                "tag_count": tag_count,
                "publish_hour": publish_hour,
                "publish_day_num": DAY_NUMBERS[publish_day],
            }
        ],
        columns=FEATURES,
    )
    predictions = {
        label: max(0, int(round(np.expm1(model.predict(input_features)[0]))))
        for label, model in models.items()
    }

    st.subheader("Estimated engagement")
    st.caption(
        "These are approximate counts learned from historical trending-video records, not probabilities or guaranteed results."
    )
    metric_columns = st.columns(3)
    metric_help = {
        "Views": "Approximate view count for a video with the selected metadata, based on the views recorded for historical trending videos.",
        "Likes": "Approximate like count for a video with the selected metadata, based on likes recorded for historical trending videos.",
        "Comments": "Approximate comment count for a video with the selected metadata, based on comments recorded for historical trending videos.",
    }
    for column, (label, value) in zip(metric_columns, predictions.items()):
        column.metric(label, f"{value:,}", help=metric_help[label])
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(str(error))