"""MCP server exposing news + SEC filings tools.

Run as a module:

    python -m alpha_agents.mcp_servers.news_server
"""

from __future__ import annotations

import asyncio

from alpha_agents.mcp_servers._shared import build_server, run_stdio

server = build_server(
    name="alpha-agents-news",
    tool_names=["fetch_news", "get_recent_filings"],
)


def main() -> None:
    asyncio.run(run_stdio(server))


if __name__ == "__main__":
    main()
