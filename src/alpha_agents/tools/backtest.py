"""Vectorized backtesting for a small catalogue of strategies.

Intentionally simple — the point is to give the agent a real, deterministic,
fast tool to evaluate hypotheses, not to replicate vectorbt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
import yfinance as yf

StrategyKind = Literal["momentum", "trend-ma", "mean-reversion", "buy-hold"]


@dataclass
class BacktestSpec:
    """Declarative description of a backtest the agent wants to run."""

    universe: list[str]
    start: date
    end: date
    kind: StrategyKind = "momentum"
    lookback: int = 63
    rebalance: int = 21  # trading days between rebalances
    top_n: int = 3


def backtest_strategy(spec: BacktestSpec) -> dict[str, Any]:
    """Run one backtest and return summary metrics + equity curve."""
    prices = _load_prices(spec.universe, spec.start, spec.end)
    if prices.empty:
        return {"error": "no price data for spec", "universe": spec.universe}

    returns = prices.pct_change().fillna(0.0)

    if spec.kind == "buy-hold":
        weights = _equal_weight_buy_hold(returns)
    elif spec.kind == "momentum":
        weights = _cross_sectional_momentum(prices, spec.lookback, spec.rebalance, spec.top_n)
    elif spec.kind == "trend-ma":
        weights = _trend_following_ma(prices, spec.lookback)
    elif spec.kind == "mean-reversion":
        weights = _mean_reversion(prices, spec.lookback, spec.top_n)
    else:  # pragma: no cover
        raise ValueError(f"unknown strategy kind {spec.kind!r}")

    # Execute at next-day open by shifting weights forward one day.
    portfolio_returns = (weights.shift(1).fillna(0.0) * returns).sum(axis=1)
    equity = (1 + portfolio_returns).cumprod()

    return _summarize(spec, portfolio_returns, equity)


# --- strategies ------------------------------------------------------------


def _equal_weight_buy_hold(returns: pd.DataFrame) -> pd.DataFrame:
    w = pd.DataFrame(1.0 / returns.shape[1], index=returns.index, columns=returns.columns)
    return w


def _cross_sectional_momentum(
    prices: pd.DataFrame, lookback: int, rebalance: int, top_n: int,
) -> pd.DataFrame:
    scores = prices.pct_change(lookback)
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for i in range(lookback, len(prices), rebalance):
        row = scores.iloc[i].dropna()
        if row.empty:
            continue
        winners = row.nlargest(top_n).index
        weights.iloc[i:i + rebalance, weights.columns.get_indexer(winners)] = 1.0 / len(winners)
    return weights


def _trend_following_ma(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    ma = prices.rolling(lookback).mean()
    signal = (prices > ma).astype(float)
    denom = signal.sum(axis=1).replace(0, np.nan)
    weights = signal.div(denom, axis=0).fillna(0.0)
    return weights


def _mean_reversion(prices: pd.DataFrame, lookback: int, top_n: int) -> pd.DataFrame:
    scores = -prices.pct_change(lookback)  # flip so biggest losers score highest
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for i in range(lookback, len(prices), 5):
        row = scores.iloc[i].dropna()
        if row.empty:
            continue
        losers = row.nlargest(top_n).index
        weights.iloc[i:i + 5, weights.columns.get_indexer(losers)] = 1.0 / len(losers)
    return weights


# --- helpers ---------------------------------------------------------------


def _load_prices(universe: list[str], start: date, end: date) -> pd.DataFrame:
    frame = yf.download(
        tickers=" ".join(universe),
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if "Close" in frame.columns.get_level_values(0):
        prices = frame["Close"]
    else:
        prices = frame
    return prices.dropna(how="all")


def _summarize(spec: BacktestSpec, returns: pd.Series, equity: pd.Series) -> dict[str, Any]:
    days = max(len(returns), 1)
    ann = 252
    total_return = float(equity.iloc[-1] - 1) if len(equity) else 0.0
    ann_return = float((1 + total_return) ** (ann / days) - 1)
    ann_vol = float(returns.std() * np.sqrt(ann)) if len(returns) else 0.0
    sharpe = float(ann_return / ann_vol) if ann_vol else 0.0
    drawdown = float((equity / equity.cummax() - 1).min()) if len(equity) else 0.0
    return {
        "kind": spec.kind,
        "universe": spec.universe,
        "start": spec.start.isoformat(),
        "end": spec.end.isoformat(),
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": drawdown,
        "num_trades": int((returns != 0).sum()),
        "equity_curve": {
            "date": [d.date().isoformat() for d in equity.index],
            "value": [float(v) for v in equity.values],
        },
    }
