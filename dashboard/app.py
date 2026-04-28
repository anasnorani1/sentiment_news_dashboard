from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh
from wordcloud import WordCloud

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ingestion.reddit_scraper import ingest_and_score, init_db
from ingestion.hn_scraper import ingest_hn_and_score
from ingestion.csv_importer import import_csv_and_score


DB_PATH = PROJECT_ROOT / "data" / "posts.db"


def load_posts(db_path: Path) -> pd.DataFrame:
    query = """
    SELECT id, subreddit, title, body, text, author,
           created_utc, created_dt, url, score, num_comments,
           keyword, sentiment_label, sentiment_score, sentiment_model
    FROM posts
    ORDER BY created_utc DESC;
    """
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    if not df.empty:
        df["created_dt"] = pd.to_datetime(df["created_dt"], errors="coerce", utc=True)
    return df


def filter_posts(df: pd.DataFrame, topic_filter: str, lookback_hours: int) -> pd.DataFrame:
    filtered = df.copy()
    if lookback_hours > 0 and not filtered.empty:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=lookback_hours)
        filtered = filtered[filtered["created_dt"] >= cutoff]
    if topic_filter:
        mask = (
            filtered["title"].fillna("").str.contains(topic_filter, case=False, regex=False)
            | filtered["body"].fillna("").str.contains(topic_filter, case=False, regex=False)
            | filtered["subreddit"].fillna("").str.contains(topic_filter, case=False, regex=False)
        )
        filtered = filtered[mask]
    return filtered


def sentiment_pie_chart(df: pd.DataFrame):
    counts = (
        df["sentiment_label"].fillna("unscored")
        .value_counts()
        .rename_axis("sentiment")
        .reset_index(name="count")
    )
    color_map = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c", "unscored": "#bdc3c7"}
    fig = px.pie(counts, names="sentiment", values="count", hole=0.45,
                 title="Sentiment Breakdown", color="sentiment", color_discrete_map=color_map)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def sentiment_trend_chart(df: pd.DataFrame):
    trend_df = df.dropna(subset=["created_dt", "sentiment_score"]).copy()
    if trend_df.empty:
        return None
    trend_df["hour_bucket"] = trend_df["created_dt"].dt.floor("h")
    agg = (
        trend_df.groupby("hour_bucket", as_index=False)
        .agg(avg_sentiment=("sentiment_score", "mean"), post_count=("id", "count"))
        .sort_values("hour_bucket")
    )
    fig = px.line(agg, x="hour_bucket", y="avg_sentiment", markers=True,
                  title="Sentiment Trend Over Time (Hourly)", hover_data=["post_count"])
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_yaxes(range=[-1, 1])
    return fig


def negative_wordcloud(df: pd.DataFrame):
    neg_text = " ".join(
        df[df["sentiment_label"] == "negative"]["text"].fillna("").astype(str).tolist()
    )
    if not neg_text.strip():
        return None
    wc = WordCloud(width=1200, height=400, background_color="white", collocations=False).generate(neg_text)
    return wc.to_array()


def render_metrics(df: pd.DataFrame) -> None:
    total = len(df)
    pos = int((df["sentiment_label"] == "positive").sum())
    neg = int((df["sentiment_label"] == "negative").sum())
    neu = int((df["sentiment_label"] == "neutral").sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Posts", total)
    col2.metric("Positive", pos, delta=None)
    col3.metric("Neutral", neu)
    col4.metric("Negative", neg)


def sidebar_reddit() -> tuple[dict, bool]:
    st.subheader("Reddit Settings")
    client_id = st.text_input("Client ID", value=os.getenv("REDDIT_CLIENT_ID", ""))
    client_secret = st.text_input("Client Secret", value=os.getenv("REDDIT_CLIENT_SECRET", ""), type="password")
    user_agent = st.text_input("User Agent", value=os.getenv("REDDIT_USER_AGENT", "sentiment-dashboard/0.1"))
    subreddit = st.text_input("Subreddit", value="technology")
    keyword = st.text_input("Keyword (optional)", value="")
    limit = st.slider("Posts per pull", 10, 200, 50, 10)
    model_name = st.selectbox("Sentiment Model", ["vader", "roberta"], key="reddit_model")
    pull = st.button("Pull Reddit Posts")
    cfg = dict(client_id=client_id, client_secret=client_secret, user_agent=user_agent,
               subreddit=subreddit, keyword=keyword, limit=limit, model_name=model_name)
    return cfg, pull


def sidebar_hn() -> tuple[dict, bool]:
    st.subheader("Hacker News Settings")
    st.caption("No credentials required — uses the public Algolia & Firebase APIs.")
    keyword = st.text_input("Keyword (leave blank for feed)", value="")
    feed = st.selectbox("Feed (when no keyword)", ["new", "top", "best"])
    limit = st.slider("Posts per pull", 10, 200, 50, 10, key="hn_limit")
    model_name = st.selectbox("Sentiment Model", ["vader", "roberta"], key="hn_model")
    pull = st.button("Pull HN Posts")
    cfg = dict(keyword=keyword, feed=feed, limit=limit, model_name=model_name)
    return cfg, pull


def sidebar_csv() -> tuple[dict, bool]:
    st.subheader("CSV / Offline Dataset")
    st.caption("Supports Sentiment140, Kaggle Reddit Comments, or any CSV with a text column.")
    local_path = st.text_input("Local file path (for large files)", placeholder=r"C:\Downloads\training.csv")
    st.caption("— or upload directly —")
    uploaded = st.file_uploader("Upload CSV (up to 1 GB)", type=["csv"])
    fmt = st.selectbox("Format", ["auto", "sentiment140", "reddit", "generic"])
    text_col = st.text_input("Text column name", value="text")
    title_col = st.text_input("Title column name (optional)", value="")
    sample = st.number_input("Row sample limit (0 = all)", min_value=0, max_value=10_000_000, value=50_000, step=10_000)
    model_name = st.selectbox("Sentiment Model", ["vader", "roberta"], key="csv_model")
    pull = st.button("Import CSV")
    cfg = dict(local_path=local_path.strip(), uploaded=uploaded, fmt=fmt, text_col=text_col,
               title_col=title_col or None, sample=int(sample) or None, model_name=model_name)
    return cfg, pull


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    st.set_page_config(page_title="Sentiment Dashboard", layout="wide")
    st.title("Real-Time Sentiment Analysis Dashboard")

    init_db(DB_PATH)

    with st.sidebar:
        st.header("Data Source")
        source = st.radio("Source", ["Hacker News", "Reddit", "CSV / Offline"], label_visibility="collapsed")
        st.divider()

        pull_triggered = False
        pull_stats: dict | None = None

        if source == "Reddit":
            cfg, pull_triggered = sidebar_reddit()
            if pull_triggered:
                if not cfg["client_id"] or not cfg["client_secret"]:
                    st.error("Fill in Reddit Client ID and Client Secret.")
                    pull_triggered = False
                else:
                    with st.spinner("Fetching from Reddit..."):
                        pull_stats = ingest_and_score(
                            db_path=DB_PATH,
                            client_id=cfg["client_id"],
                            client_secret=cfg["client_secret"],
                            user_agent=cfg["user_agent"],
                            subreddit=cfg["subreddit"],
                            keyword=cfg["keyword"] or None,
                            limit=cfg["limit"],
                            model_name=cfg["model_name"],
                        )

        elif source == "Hacker News":
            cfg, pull_triggered = sidebar_hn()
            if pull_triggered:
                try:
                    with st.spinner("Fetching from Hacker News..."):
                        pull_stats = ingest_hn_and_score(
                            db_path=DB_PATH,
                            keyword=cfg["keyword"] or None,
                            feed=cfg["feed"],
                            limit=cfg["limit"],
                            model_name=cfg["model_name"],
                        )
                except Exception as exc:
                    st.error(f"Network error — HN APIs unreachable.\n\n{exc}\n\n"
                             "Try the **CSV / Offline** source instead (no internet needed).")
                    pull_triggered = False

        else:  # CSV
            cfg, pull_triggered = sidebar_csv()
            if pull_triggered:
                local_path = cfg["local_path"]
                if local_path:
                    if not Path(local_path).exists():
                        st.error(f"File not found: {local_path}")
                        pull_triggered = False
                    else:
                        with st.spinner("Importing CSV..."):
                            pull_stats = import_csv_and_score(
                                db_path=DB_PATH,
                                csv_path=local_path,
                                fmt=cfg["fmt"],
                                text_col=cfg["text_col"],
                                title_col=cfg["title_col"],
                                model_name=cfg["model_name"],
                                sample=cfg["sample"],
                            )
                elif cfg["uploaded"] is not None:
                    import tempfile, shutil
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        shutil.copyfileobj(cfg["uploaded"], tmp)
                        tmp_path = tmp.name
                    with st.spinner("Importing CSV..."):
                        pull_stats = import_csv_and_score(
                            db_path=DB_PATH,
                            csv_path=tmp_path,
                            fmt=cfg["fmt"],
                            text_col=cfg["text_col"],
                            title_col=cfg["title_col"],
                            model_name=cfg["model_name"],
                            sample=cfg["sample"],
                        )
                else:
                    st.error("Provide a local file path or upload a CSV.")
                    pull_triggered = False

        if pull_stats:
            st.success(f"Fetched {pull_stats['fetched']} | Scored {pull_stats['scored']}")

        st.divider()
        st.subheader("Auto-refresh")
        auto_refresh = st.checkbox("Enable", value=False)
        refresh_seconds = st.slider("Interval (seconds)", 10, 300, 60, 10)

    # Main panel
    st.subheader("Filters")
    fc1, fc2 = st.columns([2, 1])
    topic_filter = fc1.text_input("Topic filter", placeholder="apple, outage, v2.0...")
    lookback_hours = fc2.number_input("Lookback (hours, 0=all)", min_value=0, max_value=720, value=0, step=6)

    posts_df = load_posts(DB_PATH)
    filtered_df = filter_posts(posts_df, topic_filter=topic_filter, lookback_hours=int(lookback_hours))

    if filtered_df.empty:
        st.info("No posts yet — pull data using the sidebar.")
    else:
        render_metrics(filtered_df)
        st.divider()

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(sentiment_pie_chart(filtered_df), use_container_width=True)
        with chart_col2:
            trend_fig = sentiment_trend_chart(filtered_df)
            if trend_fig:
                st.plotly_chart(trend_fig, use_container_width=True)
            else:
                st.info("Not enough timestamped data for a trend line.")

        st.subheader("Negative Post Word Cloud")
        wc_img = negative_wordcloud(filtered_df)
        if wc_img is None:
            st.info("No negative posts in current filter.")
        else:
            st.image(wc_img, use_container_width=True)

        st.subheader("Live Feed")
        feed_cols = ["created_dt", "subreddit", "title", "sentiment_label", "sentiment_score", "url"]
        st.dataframe(filtered_df[feed_cols].head(100), use_container_width=True)

    if auto_refresh:
        st_autorefresh(interval=refresh_seconds * 1000, key="dashboard_autorefresh")


if __name__ == "__main__":
    main()
