from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import praw
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from model.sentiment import score_dataframe


POSTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT,
    title TEXT,
    body TEXT,
    text TEXT,
    author TEXT,
    created_utc INTEGER,
    created_dt TEXT,
    url TEXT,
    score INTEGER,
    num_comments INTEGER,
    keyword TEXT,
    fetched_at TEXT,
    sentiment_label TEXT,
    sentiment_score REAL,
    sentiment_model TEXT
);
"""


INSERT_POST_SQL = """
INSERT INTO posts (
    id, subreddit, title, body, text, author, created_utc, created_dt,
    url, score, num_comments, keyword, fetched_at
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    subreddit=excluded.subreddit,
    title=excluded.title,
    body=excluded.body,
    text=excluded.text,
    author=excluded.author,
    created_utc=excluded.created_utc,
    created_dt=excluded.created_dt,
    url=excluded.url,
    score=excluded.score,
    num_comments=excluded.num_comments,
    keyword=excluded.keyword,
    fetched_at=excluded.fetched_at;
"""


def init_db(db_path: str | Path) -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(POSTS_TABLE_SQL)
        conn.commit()


def get_reddit_client(client_id: str, client_secret: str, user_agent: str) -> praw.Reddit:
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
        check_for_async=False,
    )


def _post_to_dict(post: Any, keyword: str | None = None) -> dict[str, Any]:
    created_dt = datetime.fromtimestamp(post.created_utc, tz=timezone.utc).isoformat()
    body = post.selftext or ""
    title = post.title or ""
    text = (title + "\n" + body).strip()
    return {
        "id": post.id,
        "subreddit": str(post.subreddit),
        "title": title,
        "body": body,
        "text": text,
        "author": str(post.author) if post.author else "[deleted]",
        "created_utc": int(post.created_utc),
        "created_dt": created_dt,
        "url": post.url,
        "score": int(post.score or 0),
        "num_comments": int(post.num_comments or 0),
        "keyword": keyword or "",
        "fetched_at": datetime.now(tz=timezone.utc).isoformat(),
    }


def fetch_reddit_posts(
    reddit: praw.Reddit,
    subreddit_name: str,
    keyword: str | None = None,
    limit: int = 50,
) -> pd.DataFrame:
    subreddit = reddit.subreddit(subreddit_name)

    if keyword:
        posts = subreddit.search(keyword, sort="new", time_filter="day", limit=limit)
    else:
        posts = subreddit.new(limit=limit)

    rows = [_post_to_dict(post, keyword=keyword) for post in posts]
    return pd.DataFrame(rows)


def upsert_posts(db_path: str | Path, posts_df: pd.DataFrame) -> int:
    if posts_df.empty:
        return 0

    records = [
        (
            row.id,
            row.subreddit,
            row.title,
            row.body,
            row.text,
            row.author,
            int(row.created_utc),
            row.created_dt,
            row.url,
            int(row.score),
            int(row.num_comments),
            row.keyword,
            row.fetched_at,
        )
        for row in posts_df.itertuples(index=False)
    ]

    with sqlite3.connect(db_path) as conn:
        conn.executemany(INSERT_POST_SQL, records)
        conn.commit()
    return len(records)


def load_unscored_posts(db_path: str | Path, limit: int = 500) -> pd.DataFrame:
    query = """
    SELECT id, text
    FROM posts
    WHERE sentiment_label IS NULL
    ORDER BY created_utc DESC
    LIMIT ?;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=[limit])


def update_sentiment_scores(db_path: str | Path, scored_df: pd.DataFrame, model_name: str) -> int:
    if scored_df.empty:
        return 0

    update_sql = """
    UPDATE posts
    SET sentiment_label = ?, sentiment_score = ?, sentiment_model = ?
    WHERE id = ?;
    """

    rows = [
        (row.sentiment_label, float(row.sentiment_score), model_name, row.id)
        for row in scored_df.itertuples(index=False)
    ]

    with sqlite3.connect(db_path) as conn:
        conn.executemany(update_sql, rows)
        conn.commit()
    return len(rows)


def ingest_and_score(
    db_path: str | Path,
    client_id: str,
    client_secret: str,
    user_agent: str,
    subreddit: str,
    keyword: str | None = None,
    limit: int = 50,
    model_name: str = "vader",
) -> dict[str, int]:
    init_db(db_path)
    reddit = get_reddit_client(client_id, client_secret, user_agent)

    fetched_df = fetch_reddit_posts(reddit, subreddit_name=subreddit, keyword=keyword, limit=limit)
    fetched_count = upsert_posts(db_path, fetched_df)

    unscored_df = load_unscored_posts(db_path, limit=500)
    scored_df = score_dataframe(unscored_df, text_col="text", method=model_name)
    scored_count = update_sentiment_scores(db_path, scored_df, model_name=model_name)

    return {
        "fetched": fetched_count,
        "scored": scored_count,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Reddit posts and score sentiment.")
    parser.add_argument("--db-path", default=str(PROJECT_ROOT / "data" / "posts.db"))
    parser.add_argument("--client-id", required=False)
    parser.add_argument("--client-secret", required=False)
    parser.add_argument("--user-agent", default="sentiment-dashboard/0.1")
    parser.add_argument("--subreddit", default="technology")
    parser.add_argument("--keyword", default="")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model", choices=["vader", "roberta"], default="vader")
    parser.add_argument("--loop-seconds", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = _parse_args()

    import os

    client_id = args.client_id or os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = args.client_secret or os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = args.user_agent or os.getenv("REDDIT_USER_AGENT", "sentiment-dashboard/0.1")

    if not client_id or not client_secret:
        raise ValueError("Reddit credentials missing. Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET.")

    while True:
        stats = ingest_and_score(
            db_path=args.db_path,
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            subreddit=args.subreddit,
            keyword=args.keyword or None,
            limit=args.limit,
            model_name=args.model,
        )
        print(f"Fetched: {stats['fetched']} | Scored: {stats['scored']}")

        if args.loop_seconds <= 0:
            break

        time.sleep(args.loop_seconds)


if __name__ == "__main__":
    main()
