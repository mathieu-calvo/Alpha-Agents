"""MCP server exposing equity market-data tools.

Run as a module:

    python -m alpha_agents.mcp_servers.market_data_server
"""

from __future__ import annotations

import asyncio

from alpha_agents.mcp_servers._shared import build_server, run_stdio

server = build_server(
    name="alpha-agents-market-data",
    tool_names=[
        "list_tickers_in_universe",
        "get_quote",
        "get_price_history",
        "backtest_strategy",
    ],
)


def main() -> None:
    asyncio.run(run_stdio(server))


if __name__ == "__main__":
    main()
