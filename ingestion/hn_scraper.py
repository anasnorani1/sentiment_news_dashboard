"""Path C — Hacker News ingestion via public APIs. No credentials required.

Keyword search uses the Algolia HN Search API (hn.algolia.com).
Top/new story fetching uses the official HN Firebase API (hacker-news.firebaseio.com).
Both are free, unauthenticated, and have generous rate limits.

Usage (CLI):
    python -m ingestion.hn_scraper --keyword apple --limit 50 --model vader
    python -m ingestion.hn_scraper --feed top --limit 100 --loop-seconds 300
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ingestion.reddit_scraper import init_db, upsert_posts, load_unscored_posts, update_sentiment_scores
from model.sentiment import score_dataframe


_ALGOLIA_SEARCH = "https://hn.algolia.com/api/v1/search"
_HN_ITEM = "https://hacker-news.firebaseio.com/v0/item/{id}.json"
_HN_FEEDS = {
    "top": "https://hacker-news.firebaseio.com/v0/topstories.json",
    "new": "https://hacker-news.firebaseio.com/v0/newstories.json",
    "best": "https://hacker-news.firebaseio.com/v0/beststories.json",
}
_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "Mozilla/5.0 (compatible; sentiment-dashboard/0.1)"


def _get_with_retry(url: str, params: dict | None = None, retries: int = 3, timeout: int = 12) -> requests.Response:
    """GET with exponential backoff. Raises on final failure."""
    delay = 1.5
    for attempt in range(retries):
        try:
            resp = _SESSION.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _algolia_search(keyword: str, limit: int = 50) -> list[dict[str, Any]]:
    params = {"query": keyword, "tags": "story", "hitsPerPage": min(limit, 100)}
    resp = _get_with_retry(_ALGOLIA_SEARCH, params=params)
    return resp.json().get("hits", [])


def _fetch_hn_item(item_id: int) -> dict[str, Any] | None:
    try:
        resp = _get_with_retry(_HN_ITEM.format(id=item_id), timeout=8)
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
        return None
    data = resp.json()
    if data is None or data.get("type") != "story" or data.get("dead") or data.get("deleted"):
        return None
    return data


def _algolia_hit_to_row(hit: dict[str, Any], keyword: str) -> dict[str, Any]:
    title = hit.get("title") or ""
    body = hit.get("story_text") or ""
    text = (title + "\n" + body).strip()
    created_utc = int(hit.get("created_at_i") or 0)
    return {
        "id": f"hn_{hit['objectID']}",
        "subreddit": "hackernews",
        "title": title,
        "body": body,
        "text": text,
        "author": hit.get("author") or "[unknown]",
        "created_utc": created_utc,
        "created_dt": datetime.fromtimestamp(created_utc, tz=timezone.utc).isoformat() if created_utc else "",
        "url": hit.get("url") or f"https://news.ycombinator.com/item?id={hit['objectID']}",
        "score": int(hit.get("points") or 0),
        "num_comments": int(hit.get("num_comments") or 0),
        "keyword": keyword,
        "fetched_at": datetime.now(tz=timezone.utc).isoformat(),
    }


def _hn_item_to_row(item: dict[str, Any], keyword: str) -> dict[str, Any]:
    title = item.get("title") or ""
    body = item.get("text") or ""  # Ask HN posts have HTML body
    text = (title + "\n" + body).strip()
    created_utc = int(item.get("time") or 0)
    return {
        "id": f"hn_{item['id']}",
        "subreddit": "hackernews",
        "title": title,
        "body": body,
        "text": text,
        "author": item.get("by") or "[unknown]",
        "created_utc": created_utc,
        "created_dt": datetime.fromtimestamp(created_utc, tz=timezone.utc).isoformat() if created_utc else "",
        "url": item.get("url") or f"https://news.ycombinator.com/item?id={item['id']}",
        "score": int(item.get("score") or 0),
        "num_comments": int(item.get("descendants") or 0),
        "keyword": keyword,
        "fetched_at": datetime.now(tz=timezone.utc).isoformat(),
    }


_NET_ERRORS = (requests.ConnectionError, requests.Timeout, requests.HTTPError)


def fetch_feed(feed: str = "new", limit: int = 50) -> pd.DataFrame:
    url = _HN_FEEDS.get(feed, _HN_FEEDS["new"])
    try:
        resp = _get_with_retry(url, timeout=10)
    except _NET_ERRORS as exc:
        raise requests.ConnectionError(f"Cannot reach HN Firebase API ({url}): {exc}") from exc

    ids = resp.json()[:limit]
    rows = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_fetch_hn_item, item_id): item_id for item_id in ids}
        for fut in as_completed(futures):
            item = fut.result()
            if item:
                rows.append(_hn_item_to_row(item, keyword=""))
    return pd.DataFrame(rows)


def fetch_by_keyword(keyword: str, limit: int = 50) -> pd.DataFrame:
    # Try Algolia first
    algolia_ok = False
    try:
        hits = _algolia_search(keyword, limit=limit)
        rows = [_algolia_hit_to_row(h, keyword) for h in hits if h.get("objectID")]
        if rows:
            return pd.DataFrame(rows)
        algolia_ok = True  # reachable but returned nothing
    except _NET_ERRORS:
        pass  # will try Firebase below

    # Fallback: Firebase feed + client-side filter
    print(f"[hn_scraper] Algolia {'returned no results' if algolia_ok else 'unreachable'} — "
          f"falling back to Firebase feed (keyword filter: '{keyword}')")
    try:
        df = fetch_feed(feed="new", limit=min(limit * 3, 200))
    except _NET_ERRORS as exc:
        raise requests.ConnectionError(
            "Both Algolia and HN Firebase APIs are unreachable. "
            "Check your internet connection or network firewall."
        ) from exc

    if keyword and not df.empty:
        kw_lower = keyword.lower()
        mask = (
            df["title"].str.lower().str.contains(kw_lower, na=False)
            | df["body"].str.lower().str.contains(kw_lower, na=False)
        )
        df = df[mask].copy()
        df["keyword"] = keyword
    return df.head(limit)


def ingest_hn_and_score(
    db_path: str | Path,
    keyword: str | None = None,
    feed: str = "new",
    limit: int = 50,
    model_name: str = "vader",
) -> dict[str, int]:
    init_db(db_path)

    if keyword:
        fetched_df = fetch_by_keyword(keyword, limit=limit)
    else:
        fetched_df = fetch_feed(feed=feed, limit=limit)

    fetched_count = upsert_posts(db_path, fetched_df)

    unscored_df = load_unscored_posts(db_path, limit=500)
    scored_df = score_dataframe(unscored_df, text_col="text", method=model_name)
    scored_count = update_sentiment_scores(db_path, scored_df, model_name=model_name)

    return {"fetched": fetched_count, "scored": scored_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Hacker News stories and score sentiment.")
    parser.add_argument("--db-path", default=str(PROJECT_ROOT / "data" / "posts.db"))
    parser.add_argument("--keyword", default="")
    parser.add_argument("--feed", choices=["top", "new", "best"], default="new",
                        help="Feed to use when no keyword is provided")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--model", choices=["vader", "roberta"], default="vader")
    parser.add_argument("--loop-seconds", type=int, default=0)
    args = parser.parse_args()

    while True:
        stats = ingest_hn_and_score(
            db_path=args.db_path,
            keyword=args.keyword or None,
            feed=args.feed,
            limit=args.limit,
            model_name=args.model,
        )
        print(f"Fetched: {stats['fetched']} | Scored: {stats['scored']}")

        if args.loop_seconds <= 0:
            break
        time.sleep(args.loop_seconds)


if __name__ == "__main__":
    main()
