"""Phase 5: Background ingestion daemon using APScheduler.

Pulls new Reddit posts on a fixed interval without blocking the dashboard process.
Run this in a separate terminal alongside `streamlit run dashboard/app.py`.

Usage:
    python run_scheduler.py --keyword tesla --interval 300
    python run_scheduler.py --keyword openai --subreddit technology --model roberta --interval 120
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ingestion.reddit_scraper import ingest_and_score, init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scheduled Reddit ingestion daemon.")
    parser.add_argument("--db-path", default=str(PROJECT_ROOT / "data" / "posts.db"))
    parser.add_argument("--client-id")
    parser.add_argument("--client-secret")
    parser.add_argument("--user-agent", default="sentiment-dashboard/0.1")
    parser.add_argument("--subreddit", default="technology")
    parser.add_argument("--keyword", default="")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model", choices=["vader", "roberta"], default="vader")
    parser.add_argument("--interval", type=int, default=300, help="Pull interval in seconds")
    return parser.parse_args()


def make_pull_job(db_path: str, client_id: str, client_secret: str, user_agent: str,
                  subreddit: str, keyword: str | None, limit: int, model: str):
    def job():
        log.info("Pulling posts — subreddit=%s keyword=%s", subreddit, keyword or "(none)")
        try:
            stats = ingest_and_score(
                db_path=db_path,
                client_id=client_id,
                client_secret=client_secret,
                user_agent=user_agent,
                subreddit=subreddit,
                keyword=keyword or None,
                limit=limit,
                model_name=model,
            )
            log.info("Done — fetched=%d scored=%d", stats["fetched"], stats["scored"])
        except Exception:
            log.exception("Ingestion job failed")
    return job


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = _parse_args()

    client_id = args.client_id or os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = args.client_secret or os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = args.user_agent or os.getenv("REDDIT_USER_AGENT", "sentiment-dashboard/0.1")

    if not client_id or not client_secret:
        log.error("Missing Reddit credentials. Set REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET in .env")
        sys.exit(1)

    init_db(args.db_path)

    job_fn = make_pull_job(
        db_path=args.db_path,
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
        subreddit=args.subreddit,
        keyword=args.keyword or None,
        limit=args.limit,
        model=args.model,
    )

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(job_fn, "interval", seconds=args.interval, next_run_time=datetime.utcnow())

    log.info(
        "Scheduler started — subreddit=%s keyword=%s interval=%ds model=%s",
        args.subreddit, args.keyword or "(none)", args.interval, args.model,
    )
    log.info("Press Ctrl+C to stop.")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
