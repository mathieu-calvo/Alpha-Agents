"""SEC EDGAR — recent filings for a given ticker.

Uses the public `data.sec.gov/submissions/` endpoint (no API key; requires a
polite User-Agent). Returns a compact list of recent filings with direct URLs.
"""

from __future__ import annotations

from typing import Any

import httpx

from alpha_agents.settings import settings
from alpha_agents.tools._cache import disk_cache

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


@disk_cache("sec.ticker_map")
def _ticker_to_cik() -> dict[str, int]:
    headers = {"User-Agent": settings.sec_user_agent}
    resp = httpx.get(_TICKERS_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    raw = resp.json()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in raw.values()}


@disk_cache("sec.filings")
def get_recent_filings(ticker: str, *, forms: list[str] | None = None,
                      limit: int = 10) -> dict[str, Any]:
    """Return the last `limit` filings for `ticker`, optionally filtered by form type."""
    tmap = _ticker_to_cik()
    cik = tmap.get(ticker.upper())
    if cik is None:
        return {"ticker": ticker, "error": "ticker not found in EDGAR map", "filings": []}

    headers = {"User-Agent": settings.sec_user_agent}
    resp = httpx.get(_SUBMISSIONS_URL.format(cik=cik), headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    recent = data.get("filings", {}).get("recent", {})
    filings: list[dict[str, Any]] = []
    form_filter = set(f.upper() for f in (forms or []))
    for i, form in enumerate(recent.get("form", [])):
        if form_filter and form.upper() not in form_filter:
            continue
        accession = recent["accessionNumber"][i].replace("-", "")
        filings.append({
            "form": form,
            "filed": recent["filingDate"][i],
            "report_date": recent["reportDate"][i] if recent.get("reportDate") else None,
            "primary_doc": recent["primaryDocument"][i],
            "url": (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
                f"{recent['primaryDocument'][i]}"
            ),
        })
        if len(filings) >= limit:
            break

    return {"ticker": ticker, "cik": cik, "filings": filings}
