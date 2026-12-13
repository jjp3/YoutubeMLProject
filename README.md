# YouTube Engagement Estimator

Interactive Streamlit app for estimating views, likes, and comments from title length, tag count, publish day, and publish time. The app fits cached Ridge regression models from `youtube.csv` on first load.

Video duration is included as an input, but is informational only: the source dataset has no duration column, so the current models cannot use it.

## Run locally

From this directory, install the dependencies and start Streamlit:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Keep `youtube.csv` in the same directory as `app.py`.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository, including `app.py`, `requirements.txt`, and `youtube.csv`.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Deploy. The models are trained once and cached when the app first loads.

The source CSV is about 83 MB. Include it in the repository or change `DATA_PATH` to an accessible hosted copy before deployment.