"""Load and validate golden eval scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_HERE = Path(__file__).parent


class ExpectedOutcome(BaseModel):
    regime_options: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    recommendation_bias: Literal[
        "bullish", "bearish", "defensive", "neutral", "any",
    ] = "any"
    max_trajectory_steps: int = 40


class Scenario(BaseModel):
    id: str
    question: str
    universe: list[str] = Field(default_factory=list)
    as_of: str | None = None
    expected: ExpectedOutcome


def load_all() -> list[Scenario]:
    """Load every `*.json` scenario shipped in this directory."""
    scenarios: list[Scenario] = []
    for path in sorted(_HERE.glob("*.json")):
        scenarios.append(Scenario.model_validate(json.loads(path.read_text())))
    return scenarios


def load_one(scenario_id: str) -> Scenario:
    for s in load_all():
        if s.id == scenario_id:
            return s
    raise KeyError(f"unknown scenario: {scenario_id!r}")
