"""Convert Python tool functions into provider-agnostic `ToolDefinition`s.

Each entry declares a JSON Schema for the tool's arguments so any provider
adapter can register it for function calling and so the MCP servers can
publish the same surface.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from alpha_agents.providers.base import ToolDefinition
from alpha_agents.tools.backtest import BacktestSpec, backtest_strategy
from alpha_agents.tools.macro_data import get_macro_series, macro_snapshot
from alpha_agents.tools.market_data import (
    get_price_history,
    get_quote,
    list_tickers_in_universe,
)
from alpha_agents.tools.news import fetch_news
from alpha_agents.tools.sec import get_recent_filings


@dataclass(frozen=True)
class Tool:
    """A callable exposed to agents + MCP servers."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(self.name, self.description, self.parameters)


ALL_TOOLS: list[Tool] = [
    Tool(
        name="list_tickers_in_universe",
        description="List tickers belonging to a named equity universe.",
        parameters={
            "type": "object",
            "properties": {
                "universe": {
                    "type": "string",
                    "description": "e.g. 'us-tech', 'us-banks', 'sp500-top10'.",
                },
            },
            "required": ["universe"],
        },
        fn=list_tickers_in_universe,
    ),
    Tool(
        name="get_quote",
        description="Latest price + summary statistics for a single ticker.",
        parameters={
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
        fn=get_quote,
    ),
    Tool(
        name="get_price_history",
        description="Daily OHLCV history for a ticker between two ISO dates.",
        parameters={
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "start": {"type": "string", "description": "YYYY-MM-DD"},
                "end": {"type": "string", "description": "YYYY-MM-DD"},
                "interval": {"type": "string", "default": "1d"},
            },
            "required": ["ticker", "start", "end"],
        },
        fn=get_price_history,
    ),
    Tool(
        name="macro_snapshot",
        description="Latest values + 1m/3m/12m deltas for a curated macro bundle (FRED).",
        parameters={"type": "object", "properties": {}},
        fn=macro_snapshot,
    ),
    Tool(
        name="get_macro_series",
        description="Historical time series for one FRED series id.",
        parameters={
            "type": "object",
            "properties": {
                "series_id": {"type": "string"},
                "years": {"type": "integer", "default": 5},
            },
            "required": ["series_id"],
        },
        fn=get_macro_series,
    ),
    Tool(
        name="fetch_news",
        description="Recent headlines from public market RSS feeds, optionally keyword-filtered.",
        parameters={
            "type": "object",
            "properties": {
                "feeds": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string"},
                "since_hours": {"type": "integer", "default": 48},
                "limit": {"type": "integer", "default": 30},
            },
        },
        fn=fetch_news,
    ),
    Tool(
        name="get_recent_filings",
        description="Recent SEC EDGAR filings for a ticker (optional form-type filter).",
        parameters={
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "forms": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["ticker"],
        },
        fn=get_recent_filings,
    ),
    Tool(
        name="backtest_strategy",
        description=(
            "Backtest a strategy on a universe. `kind` is one of "
            "'momentum', 'trend-ma', 'mean-reversion', 'buy-hold'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "universe": {"type": "array", "items": {"type": "string"}},
                "start": {"type": "string", "description": "YYYY-MM-DD"},
                "end": {"type": "string", "description": "YYYY-MM-DD"},
                "kind": {"type": "string", "enum": [
                    "momentum", "trend-ma", "mean-reversion", "buy-hold",
                ]},
                "lookback": {"type": "integer", "default": 63},
                "rebalance": {"type": "integer", "default": 21},
                "top_n": {"type": "integer", "default": 3},
            },
            "required": ["universe", "start", "end"],
        },
        fn=lambda **kw: backtest_strategy(_to_spec(kw)),
    ),
]


def tool_definitions(names: list[str] | None = None) -> list[ToolDefinition]:
    """Return `ToolDefinition`s for all tools (or a filtered subset)."""
    tools = ALL_TOOLS if names is None else [t for t in ALL_TOOLS if t.name in names]
    return [t.to_definition() for t in tools]


def get_tool(name: str) -> Tool:
    for t in ALL_TOOLS:
        if t.name == name:
            return t
    raise KeyError(f"unknown tool: {name!r}")


def _to_spec(kw: dict[str, Any]) -> BacktestSpec:
    from datetime import date

    return BacktestSpec(
        universe=list(kw["universe"]),
        start=date.fromisoformat(kw["start"]),
        end=date.fromisoformat(kw["end"]),
        kind=kw.get("kind", "momentum"),
        lookback=int(kw.get("lookback", 63)),
        rebalance=int(kw.get("rebalance", 21)),
        top_n=int(kw.get("top_n", 3)),
    )
