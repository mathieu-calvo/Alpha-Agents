"""Backtest engine tests — offline, uses a synthetic price series."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha_agents.tools import backtest as backtest_module
from alpha_agents.tools.backtest import BacktestSpec, backtest_strategy


def _synthetic_prices(tickers: list[str], days: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=days, freq="B")
    data: dict[str, np.ndarray] = {}
    for i, t in enumerate(tickers):
        drift = 0.0003 + 0.0001 * i
        vol = 0.012 + 0.002 * i
        returns = rng.normal(drift, vol, size=days)
        data[t] = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame(data, index=dates)


def test_buy_hold_runs() -> None:
    universe = ["AAA", "BBB", "CCC"]
    with patch.object(backtest_module, "_load_prices", return_value=_synthetic_prices(universe)):
        result = backtest_strategy(BacktestSpec(
            universe=universe,
            start=date(2022, 1, 1), end=date(2024, 1, 1),
            kind="buy-hold",
        ))
    assert "sharpe" in result
    assert result["num_trades"] > 0
    assert result["kind"] == "buy-hold"


def test_momentum_emits_equity_curve() -> None:
    universe = ["AAA", "BBB", "CCC", "DDD"]
    with patch.object(backtest_module, "_load_prices", return_value=_synthetic_prices(universe)):
        result = backtest_strategy(BacktestSpec(
            universe=universe,
            start=date(2022, 1, 1), end=date(2024, 1, 1),
            kind="momentum", lookback=20, rebalance=10, top_n=2,
        ))
    curve = result["equity_curve"]
    assert len(curve["date"]) == len(curve["value"]) > 0
    assert abs(curve["value"][0] - 1.0) < 0.05  # starts near 1
