"""Market-relevant news via public RSS feeds.

Free, zero-config. Swap in a paid feed (NewsAPI, GDELT, Bloomberg) by
reimplementing `fetch_news` while keeping the return shape.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser

from alpha_agents.tools._cache import disk_cache

# Broad, reliable, license-friendly feeds.
_FEEDS: dict[str, str] = {
    "reuters-business": "https://feeds.reuters.com/reuters/businessNews",
    "reuters-markets": "https://feeds.reuters.com/reuters/marketsNews",
    "wsj-markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "ft-markets": "https://www.ft.com/markets?format=rss",
    "fed-press-releases": "https://www.federalreserve.gov/feeds/press_all.xml",
    "bls-econ-releases": "https://www.bls.gov/feed/bls_latest.rss",
}


@disk_cache("news.fetch")
def fetch_news(
    *,
    feeds: list[str] | None = None,
    query: str | None = None,
    since_hours: int = 48,
    limit: int = 30,
) -> dict[str, Any]:
    """Aggregate recent headlines from public feeds.

    - `feeds`: feed keys from the registry (default: all).
    - `query`: case-insensitive keyword filter over title + summary.
    - `since_hours`: discard items older than this window.
    """
    keys = feeds or list(_FEEDS)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    items: list[dict[str, Any]] = []

    for key in keys:
        url = _FEEDS.get(key)
        if not url:
            continue
        parsed = feedparser.parse(url)
        for entry in parsed.entries:
            published = _parse_date(entry)
            if published is None or published < cutoff:
                continue
            text = f"{entry.get('title', '')} {entry.get('summary', '')}"
            if query and query.lower() not in text.lower():
                continue
            items.append({
                "title": entry.get("title", "").strip(),
                "source": key,
                "published_at": published.isoformat(),
                "url": entry.get("link"),
                "summary": _strip_html(entry.get("summary", ""))[:400],
            })

    items.sort(key=lambda x: x["published_at"], reverse=True)
    return {"items": items[:limit], "feeds_queried": keys}


def _parse_date(entry: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        tup = entry.get(key)
        if tup:
            return datetime(*tup[:6], tzinfo=timezone.utc)
    return None


def _strip_html(text: str) -> str:
    import re
    return re.sub(r"<[^>]+>", "", text).strip()
