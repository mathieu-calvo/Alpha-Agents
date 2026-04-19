"""Tests for the JSON-extraction helper used by `Agent._structured`."""

from __future__ import annotations

import pytest

from alpha_agents.agents.base import _extract_json


def test_fenced_json_block() -> None:
    text = 'Here is the memo:\n\n```json\n{"a": 1, "b": [2, 3]}\n```\nDone.'
    assert _extract_json(text) == {"a": 1, "b": [2, 3]}


def test_bare_json_object() -> None:
    text = 'Prefix text {"regime": "disinflation", "confidence": 0.7} trailing.'
    assert _extract_json(text) == {"regime": "disinflation", "confidence": 0.7}


def test_nested_braces() -> None:
    text = '{"outer": {"inner": {"deep": 1}}}'
    assert _extract_json(text) == {"outer": {"inner": {"deep": 1}}}


def test_missing_json_raises() -> None:
    with pytest.raises(ValueError):
        _extract_json("there is nothing here")
