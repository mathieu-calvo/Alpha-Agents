"""MCP server exposing FRED macro-indicator tools.

Run as a module:

    python -m alpha_agents.mcp_servers.macro_server
"""

from __future__ import annotations

import asyncio

from alpha_agents.mcp_servers._shared import build_server, run_stdio

server = build_server(
    name="alpha-agents-macro",
    tool_names=["macro_snapshot", "get_macro_series"],
)


def main() -> None:
    asyncio.run(run_stdio(server))


if __name__ == "__main__":
    main()
