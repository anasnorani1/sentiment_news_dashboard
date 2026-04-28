"""Path B — Import static CSV datasets (Kaggle, Pushshift, etc.) into the posts DB.

Supports common dataset layouts automatically, with a custom-mapping fallback.

Supported auto-detected formats:
  Sentiment140 (Twitter)  — columns: target, ids, date, flag, user, text
  Reddit Comments (Kaggle) — columns: id, subreddit, body, score, created_utc, author
  Generic                  — any CSV with at least a 'text' column

Usage:
    python -m ingestion.csv_importer --file data/sentiment140.csv --format sentiment140
    python -m ingestion.csv_importer --file data/reddit_comments.csv --format reddit
    python -m ingestion.csv_importer --file data/custom.csv --text-col comment --title-col headline
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ingestion.reddit_scraper import init_db, upsert_posts, load_unscored_posts, update_sentiment_scores
from model.sentiment import score_dataframe


def _stable_id(prefix: str, row_index: int, text: str) -> str:
    digest = hashlib.md5(f"{row_index}{text}".encode()).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _load_sentiment140(path: Path) -> pd.DataFrame:
    col_names = ["target", "ids", "date", "flag", "user", "text"]
    df = pd.read_csv(path, header=None, names=col_names, encoding="latin-1", low_memory=False)
    now = datetime.now(tz=timezone.utc).isoformat()
    rows = []
    for i, row in df.iterrows():
        text = str(row["text"]) if pd.notna(row["text"]) else ""
        rows.append({
            "id": _stable_id("tw", i, text),
            "subreddit": "twitter",
            "title": "",
            "body": text,
            "text": text,
            "author": str(row.get("user", "")) or "[unknown]",
            "created_utc": 0,
            "created_dt": str(row.get("date", "")),
            "url": "",
            "score": 0,
            "num_comments": 0,
            "keyword": "kaggle-sentiment140",
            "fetched_at": now,
        })
    return pd.DataFrame(rows)


def _load_reddit_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower()
    now = datetime.now(tz=timezone.utc).isoformat()
    rows = []
    for i, row in df.iterrows():
        body = str(row.get("body", row.get("selftext", row.get("text", "")))) or ""
        title = str(row.get("title", "")) or ""
        text = (title + "\n" + body).strip()
        created = int(row["created_utc"]) if "created_utc" in row and pd.notna(row["created_utc"]) else 0
        post_id = str(row["id"]) if "id" in row and pd.notna(row["id"]) else _stable_id("rd", i, text)
        rows.append({
            "id": f"csv_{post_id}",
            "subreddit": str(row.get("subreddit", "")) or "unknown",
            "title": title,
            "body": body,
            "text": text,
            "author": str(row.get("author", "")) or "[unknown]",
            "created_utc": created,
            "created_dt": datetime.fromtimestamp(created, tz=timezone.utc).isoformat() if created else "",
            "url": str(row.get("url", row.get("permalink", ""))) or "",
            "score": int(row["score"]) if "score" in row and pd.notna(row["score"]) else 0,
            "num_comments": int(row["num_comments"]) if "num_comments" in row and pd.notna(row.get("num_comments")) else 0,
            "keyword": "kaggle-reddit",
            "fetched_at": now,
        })
    return pd.DataFrame(rows)


def _load_generic(path: Path, text_col: str, title_col: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower()

    if text_col not in df.columns:
        available = ", ".join(df.columns)
        raise ValueError(f"Column '{text_col}' not found. Available: {available}")

    now = datetime.now(tz=timezone.utc).isoformat()
    rows = []
    for i, row in df.iterrows():
        body = str(row[text_col]) if pd.notna(row[text_col]) else ""
        title = str(row[title_col]) if title_col and title_col in df.columns and pd.notna(row.get(title_col)) else ""
        text = (title + "\n" + body).strip()
        rows.append({
            "id": _stable_id("gen", i, text),
            "subreddit": str(row.get("subreddit", row.get("source", "csv"))) or "csv",
            "title": title,
            "body": body,
            "text": text,
            "author": str(row.get("author", row.get("user", ""))) or "[unknown]",
            "created_utc": 0,
            "created_dt": "",
            "url": str(row.get("url", row.get("link", ""))) or "",
            "score": int(row["score"]) if "score" in row and pd.notna(row.get("score")) else 0,
            "num_comments": 0,
            "keyword": "csv-import",
            "fetched_at": now,
        })
    return pd.DataFrame(rows)


def import_csv_and_score(
    db_path: str | Path,
    csv_path: str | Path,
    fmt: str = "auto",
    text_col: str = "text",
    title_col: str | None = None,
    model_name: str = "vader",
    sample: int | None = None,
) -> dict[str, int]:
    init_db(db_path)
    csv_path = Path(csv_path)

    if fmt == "auto":
        header = pd.read_csv(csv_path, nrows=0).columns.str.strip().str.lower().tolist()
        first_col = header[0] if header else ""

        if "target" in header and "ids" in header and "flag" in header:
            # File has a proper header matching Sentiment140 names
            fmt = "sentiment140"
        elif "subreddit" in header or "selftext" in header:
            fmt = "reddit"
        elif first_col in ("0", "2", "4"):
            # No header row — pandas read the first data value as col name.
            # Sentiment140 labels are always 0, 2, or 4.
            fmt = "sentiment140"
        else:
            fmt = "generic"

    if fmt == "sentiment140":
        posts_df = _load_sentiment140(csv_path)
    elif fmt == "reddit":
        posts_df = _load_reddit_csv(csv_path)
    else:
        posts_df = _load_generic(csv_path, text_col=text_col, title_col=title_col)

    if sample:
        posts_df = posts_df.sample(min(sample, len(posts_df)), random_state=42)

    fetched_count = upsert_posts(db_path, posts_df)

    unscored_df = load_unscored_posts(db_path, limit=len(posts_df) + 100)
    scored_df = score_dataframe(unscored_df, text_col="text", method=model_name)
    scored_count = update_sentiment_scores(db_path, scored_df, model_name=model_name)

    return {"fetched": fetched_count, "scored": scored_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a CSV dataset into the posts database.")
    parser.add_argument("--db-path", default=str(PROJECT_ROOT / "data" / "posts.db"))
    parser.add_argument("--file", required=True, help="Path to the CSV file")
    parser.add_argument("--format", choices=["auto", "sentiment140", "reddit", "generic"],
                        default="auto", dest="fmt")
    parser.add_argument("--text-col", default="text", help="Column name for post text")
    parser.add_argument("--title-col", default=None, help="Column name for title (optional)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Import a random sample of N rows (useful for large datasets)")
    parser.add_argument("--model", choices=["vader", "roberta"], default="vader")
    args = parser.parse_args()

    stats = import_csv_and_score(
        db_path=args.db_path,
        csv_path=args.file,
        fmt=args.fmt,
        text_col=args.text_col,
        title_col=args.title_col,
        model_name=args.model,
        sample=args.sample,
    )
    print(f"Imported: {stats['fetched']} rows | Scored: {stats['scored']}")


if __name__ == "__main__":
    main()
