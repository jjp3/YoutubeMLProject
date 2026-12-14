# YouTube Engagement Estimator

Interactive Streamlit app for estimating views from video metadata using the compatible tuned XGBoost pipeline in `best_youtube_model_demo.pkl`.

The source dataset has no video-duration column. The XGBoost pipeline also uses title word count, uppercase share, days to trending, category, country, and availability settings.

## Run locally

From this directory, install the dependencies and start Streamlit:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Keep `youtube.csv` in the same directory as `app.py`.

To regenerate the demo model, keep `youtube_cleaned.csv` beside `train_model.py` and run:

```bash
python train_model.py
```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository, including `app.py`, `train_model.py`, `requirements.txt`, `youtube.csv`, and `best_youtube_model_demo.pkl`.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Deploy. The models are trained once and cached when the app first loads.

The source CSV is about 83 MB and the model artifact is about 49 MB. Both are below GitHub's 100 MB per-file limit. The cleaned CSV is only needed to regenerate the model; it is not required by the deployed app.