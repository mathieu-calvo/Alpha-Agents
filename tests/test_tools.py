"""Tool-layer smoke tests. Only the pure / offline tools are exercised here."""

from __future__ import annotations

import pytest

from alpha_agents.tools import ALL_TOOLS, list_tickers_in_universe, tool_definitions


def test_universe_catalog_is_non_empty() -> None:
    tickers = list_tickers_in_universe("us-tech")
    assert len(tickers) >= 3
    assert "AAPL" in tickers


def test_unknown_universe_raises() -> None:
    with pytest.raises(ValueError):
        list_tickers_in_universe("not-a-universe")


def test_all_tools_have_valid_schemas() -> None:
    # each ToolDefinition must have a dict parameters object and a string name
    definitions = tool_definitions()
    assert len(definitions) == len(ALL_TOOLS)
    for td in definitions:
        assert isinstance(td.name, str) and td.name
        assert isinstance(td.description, str) and td.description
        assert isinstance(td.parameters, dict)
        assert td.parameters.get("type") == "object"


def test_tool_registry_names_unique() -> None:
    names = [t.name for t in ALL_TOOLS]
    assert len(names) == len(set(names)), f"duplicate tool names: {names}"
