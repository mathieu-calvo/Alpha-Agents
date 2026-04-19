"""Pydantic contracts that flow between agents.

Every agent's output is a `BaseModel` subclass; the orchestrator threads them
through a `RunState`. Typed contracts keep specialists loosely coupled and make
eval targets trivial to express.
"""

from alpha_agents.schemas.macro import MacroBrief, MacroIndicator, RegimeLabel
from alpha_agents.schemas.memo import InvestmentMemo, MemoSection
from alpha_agents.schemas.news import NewsDigest, NewsItem, NewsSentiment
from alpha_agents.schemas.run_state import AgentEvent, RunState, RunStatus
from alpha_agents.schemas.strategy import (
    BacktestResult,
    CriticReview,
    Hypothesis,
    StrategyKind,
)

__all__ = [
    "AgentEvent",
    "BacktestResult",
    "CriticReview",
    "Hypothesis",
    "InvestmentMemo",
    "MacroBrief",
    "MacroIndicator",
    "MemoSection",
    "NewsDigest",
    "NewsItem",
    "NewsSentiment",
    "RegimeLabel",
    "RunState",
    "RunStatus",
    "StrategyKind",
]
