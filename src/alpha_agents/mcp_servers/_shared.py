"""Shared helpers for building MCP servers from `alpha_agents.tools`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool as MCPTool

from alpha_agents.tools.registry import ALL_TOOLS, Tool, get_tool


def build_server(name: str, tool_names: Iterable[str]) -> Server:
    """Build an MCP server that exposes the named subset of `ALL_TOOLS`."""
    server: Server = Server(name)
    tools: list[Tool] = [get_tool(n) for n in tool_names]

    @server.list_tools()
    async def list_tools() -> list[MCPTool]:
        return [
            MCPTool(name=t.name, description=t.description, inputSchema=t.parameters)
            for t in tools
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        tool = get_tool(name)
        result = await asyncio.to_thread(tool.fn, **arguments)
        return [TextContent(type="text", text=json.dumps(result, default=str))]

    return server


async def run_stdio(server: Server) -> None:
    """Serve the given MCP server over stdio (the standard transport)."""
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def all_tool_names() -> list[str]:
    return [t.name for t in ALL_TOOLS]
