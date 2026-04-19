"""Strategy hypothesis + backtest + critique schemas."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

StrategyKind = Literal[
    "trend-following",
    "mean-reversion",
    "momentum",
    "pairs-trade",
    "carry",
    "volatility",
    "factor-tilt",
    "event-driven",
]


class Hypothesis(BaseModel):
    """A testable trading idea proposed by the hypothesis agent."""

    name: str
    kind: StrategyKind
    universe: list[str] = Field(description="Tickers or index names the strategy trades.")
    rationale: str = Field(description="Why this fits the current macro regime.")
    rules: str = Field(description="Entry/exit rules in plain language.")
    params: dict[str, float | int | str] = Field(
        default_factory=dict, description="Parameters consumed by the backtest."
    )
    start: date
    end: date
    expected_sharpe: float | None = None


class BacktestResult(BaseModel):
    """Quantitative outcome of a single backtest."""

    hypothesis_name: str
    start: date
    end: date
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    hit_rate: float | None = None
    num_trades: int
    notes: str | None = None


class CriticReview(BaseModel):
    """Independent review flagging overfitting, data issues, regime-fit problems."""

    hypothesis_name: str
    verdict: Literal["promising", "mixed", "reject"]
    concerns: list[str]
    overfitting_risk: float = Field(ge=0.0, le=1.0)
    robustness_tests_suggested: list[str] = Field(default_factory=list)
    summary: str
