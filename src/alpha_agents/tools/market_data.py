"""Equity market data — prices, quotes, simple fundamentals.

Backed by yfinance for zero-config demos. Returns plain dict/list shapes so the
results round-trip cleanly through tool calls and the disk cache.
"""

from __future__ import annotations

from typing import Any

import yfinance as yf

from alpha_agents.tools._cache import disk_cache

# A handful of demo universes used by notebooks and the Streamlit app.
_UNIVERSES: dict[str, list[str]] = {
    "us-tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"],
    "us-banks": ["JPM", "BAC", "WFC", "C", "GS", "MS"],
    "us-energy": ["XOM", "CVX", "COP", "EOG", "PSX"],
    "us-defensive": ["JNJ", "PG", "KO", "WMT", "PFE"],
    "sp500-top10": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
                    "META", "BRK-B", "LLY", "AVGO", "TSLA"],
}


def list_tickers_in_universe(universe: str) -> list[str]:
    """Return tickers for a named universe; raises if unknown."""
    if universe not in _UNIVERSES:
        raise ValueError(
            f"Unknown universe {universe!r}. Known: {sorted(_UNIVERSES)}"
        )
    return list(_UNIVERSES[universe])


@disk_cache("market_data.quote")
def get_quote(ticker: str) -> dict[str, Any]:
    """Latest quote + key summary statistics for a single ticker."""
    t = yf.Ticker(ticker)
    info = t.fast_info
    return {
        "ticker": ticker,
        "last_price": float(getattr(info, "last_price", 0.0) or 0.0),
        "previous_close": float(getattr(info, "previous_close", 0.0) or 0.0),
        "currency": getattr(info, "currency", "USD"),
        "market_cap": float(getattr(info, "market_cap", 0.0) or 0.0),
        "year_high": float(getattr(info, "year_high", 0.0) or 0.0),
        "year_low": float(getattr(info, "year_low", 0.0) or 0.0),
    }


@disk_cache("market_data.history")
def get_price_history(
    ticker: str,
    *,
    start: str,
    end: str,
    interval: str = "1d",
) -> dict[str, Any]:
    """OHLCV history for `ticker` between ISO dates `start` and `end`.

    Returns columnar dict: {"date": [...], "open": [...], "close": [...], ...}
    """
    frame = yf.Ticker(ticker).history(start=start, end=end, interval=interval, auto_adjust=True)
    if frame.empty:
        return {"ticker": ticker, "date": [], "open": [], "high": [],
                "low": [], "close": [], "volume": []}
    frame = frame.reset_index()
    return {
        "ticker": ticker,
        "date": [d.date().isoformat() for d in frame["Date"]],
        "open": [float(v) for v in frame["Open"]],
        "high": [float(v) for v in frame["High"]],
        "low": [float(v) for v in frame["Low"]],
        "close": [float(v) for v in frame["Close"]],
        "volume": [int(v) for v in frame["Volume"]],
    }
