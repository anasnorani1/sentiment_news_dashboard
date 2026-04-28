# Real-Time Sentiment Dashboard (Reddit)

A starter project for tracking brand/topic sentiment from Reddit in near real time.

## Features

- Reddit ingestion with PRAW
- SQLite storage (`data/posts.db`)
- Sentiment models:
  - Baseline: VADER (fast)
  - Advanced: CardiffNLP RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment`)
- Streamlit dashboard:
  - Live feed of posts
  - Sentiment breakdown pie chart
  - Hourly sentiment trend line
  - Word cloud of negative posts
  - Topic filter

## Project Structure

```text
sentiment-dashboard/
|-- data/
|   `-- posts.db
|-- ingestion/
|   `-- reddit_scraper.py
|-- model/
|   `-- sentiment.py
|-- dashboard/
|   `-- app.py
`-- requirements.txt
```

## 1) Setup

```powershell
cd d:\sentiment-dashboard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Reddit API Credentials

1. Create a Reddit app at https://www.reddit.com/prefs/apps
2. Copy `.env.example` to `.env`
3. Fill values:

```env
REDDIT_CLIENT_ID=...
REDDIT_CLIENT_SECRET=...
REDDIT_USER_AGENT=sentiment-dashboard/0.1 by your_username
```

## 3) Run Ingestion Once (Optional)

```powershell
python -m ingestion.reddit_scraper --subreddit technology --keyword apple --limit 50 --model vader
```

Continuous pull every 60 seconds:

```powershell
python -m ingestion.reddit_scraper --subreddit technology --keyword apple --limit 50 --model vader --loop-seconds 60
```

## 4) Run Dashboard

```powershell
streamlit run dashboard/app.py
```

Use sidebar controls to pull latest posts, switch model, and enable auto-refresh.

## Notes

- Start with `vader` for speed.
- `roberta` is more accurate but slower and downloads model weights on first use.
- If you want historical/offline testing, you can ingest a Kaggle sentiment CSV into `posts.db` as a next step.
