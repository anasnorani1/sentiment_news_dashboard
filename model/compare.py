"""Phase 4: Compare VADER vs RoBERTa accuracy on stored posts.

Usage:
    python -m model.compare --db-path data/posts.db --sample 200
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from model.sentiment import score_dataframe


def load_scored_posts(db_path: Path, limit: int) -> pd.DataFrame:
    query = """
    SELECT id, text, sentiment_label AS roberta_label
    FROM posts
    WHERE sentiment_label IS NOT NULL AND text IS NOT NULL AND text != ''
    ORDER BY RANDOM()
    LIMIT ?;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=[limit])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=str(PROJECT_ROOT / "data" / "posts.db"))
    parser.add_argument("--sample", type=int, default=200)
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        sys.exit(1)

    posts = load_scored_posts(db_path, limit=args.sample)
    if posts.empty:
        print("No scored posts found. Run ingestion first.")
        sys.exit(1)

    print(f"Loaded {len(posts)} posts for comparison.")

    # VADER scores (ground-truth reference is whatever model scored them first)
    vader_df = score_dataframe(posts[["id", "text"]], text_col="text", method="vader")

    y_ref = posts["roberta_label"].tolist()  # labels already in DB
    y_vader = vader_df["sentiment_label"].tolist()

    labels = ["negative", "neutral", "positive"]

    print("\n=== VADER vs Stored Labels ===")
    print(classification_report(y_ref, y_vader, labels=labels, zero_division=0))
    print("Confusion matrix (rows=stored, cols=VADER):")
    print(confusion_matrix(y_ref, y_vader, labels=labels))

    print("\nRe-scoring sample with RoBERTa for direct model comparison...")
    roberta_df = score_dataframe(posts[["id", "text"]], text_col="text", method="roberta")
    y_roberta = roberta_df["sentiment_label"].tolist()

    print("\n=== RoBERTa vs VADER agreement ===")
    print(classification_report(y_vader, y_roberta, labels=labels, zero_division=0))

    agreement_rate = sum(a == b for a, b in zip(y_vader, y_roberta)) / len(y_vader)
    print(f"\nModel agreement rate: {agreement_rate:.1%}")


if __name__ == "__main__":
    main()
