"""MCP servers that expose the `alpha_agents.tools` functions over the
Model Context Protocol.

Each server is a stand-alone entry point — run one per process in production,
or use the helpers in `notebooks/03_mcp_servers.ipynb` to launch them
in-process for demos. Every server reuses the exact Python functions the
in-process agents call, so there's only one tool implementation to maintain.
"""
