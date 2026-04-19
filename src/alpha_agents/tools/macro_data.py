"""Macro indicators via FRED (St. Louis Fed) — free API, requires a key."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from fredapi import Fred

from alpha_agents.settings import settings
from alpha_agents.tools._cache import disk_cache

# Curated indicator bundle covering growth, inflation, rates, risk, dollar.
MACRO_BUNDLE: dict[str, str] = {
    "GDP": "Real GDP (annualized % change)",
    "CPIAUCSL": "CPI — All items",
    "CORESTICKM159SFRBATL": "Sticky core CPI (12-month)",
    "UNRATE": "Unemployment rate",
    "DGS2": "2-year Treasury yield",
    "DGS10": "10-year Treasury yield",
    "T10Y2Y": "10y–2y Treasury spread",
    "DFF": "Fed Funds effective rate",
    "DTWEXBGS": "Broad USD index",
    "VIXCLS": "VIX",
    "BAMLH0A0HYM2": "High-yield option-adjusted spread",
}


def _client() -> Fred:
    if not settings.fred_api_key:
        raise RuntimeError("FRED_API_KEY is not set in the environment.")
    return Fred(api_key=settings.fred_api_key)


@disk_cache("macro.series")
def get_macro_series(series_id: str, *, years: int = 5) -> dict[str, Any]:
    """Time series for one FRED series over the last `years`."""
    start = date.today() - timedelta(days=365 * years)
    series = _client().get_series(series_id, observation_start=start)
    return {
        "series_id": series_id,
        "label": MACRO_BUNDLE.get(series_id, series_id),
        "date": [d.date().isoformat() for d in series.index],
        "value": [None if v != v else float(v) for v in series.values],  # NaN → None
    }


@disk_cache("macro.snapshot")
def macro_snapshot() -> dict[str, Any]:
    """Latest values + 1m / 3m / 12m deltas for each indicator in `MACRO_BUNDLE`."""
    client = _client()
    out: list[dict[str, Any]] = []
    for sid, label in MACRO_BUNDLE.items():
        try:
            series = client.get_series(sid).dropna()
            if series.empty:
                continue
            latest = float(series.iloc[-1])
            latest_date = series.index[-1].date().isoformat()
            out.append({
                "series_id": sid,
                "label": label,
                "latest_value": latest,
                "latest_date": latest_date,
                "change_1m": _pct_change(series, 21),
                "change_3m": _pct_change(series, 63),
                "change_1y": _pct_change(series, 252),
                "source": "FRED",
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"series_id": sid, "label": label, "error": str(exc)})
    return {"indicators": out}


def _pct_change(series: Any, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    latest = float(series.iloc[-1])
    prior = float(series.iloc[-periods - 1])
    if prior == 0:
        return None
    return (latest - prior) / abs(prior)
