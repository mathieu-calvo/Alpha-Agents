"""Pure-Python tools the agents (and MCP servers) call into.

Each tool is an ordinary function with typed arguments and a JSON-serializable
return value. The `registry` module exposes them as provider-agnostic
`ToolDefinition`s so any agent can wire them up without per-SDK glue.
"""

from alpha_agents.tools.backtest import BacktestSpec, backtest_strategy
from alpha_agents.tools.macro_data import get_macro_series, macro_snapshot
from alpha_agents.tools.market_data import (
    get_price_history,
    get_quote,
    list_tickers_in_universe,
)
from alpha_agents.tools.news import fetch_news
from alpha_agents.tools.registry import ALL_TOOLS, tool_definitions
from alpha_agents.tools.sec import get_recent_filings

__all__ = [
    "ALL_TOOLS",
    "BacktestSpec",
    "backtest_strategy",
    "fetch_news",
    "get_macro_series",
    "get_price_history",
    "get_quote",
    "get_recent_filings",
    "list_tickers_in_universe",
    "macro_snapshot",
    "tool_definitions",
]
