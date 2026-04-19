"""Specialist agents.

Each agent is a small, purpose-built callable that:

1. Reads what it needs from `RunState`,
2. Prompts an `LLMProvider` (possibly with tools and/or extended thinking),
3. Validates the output against a Pydantic schema,
4. Writes the artifact back to the state and emits trajectory events.

The orchestrator (see `alpha_agents.orchestrator.graph`) decides the order.
"""

from alpha_agents.agents.base import Agent, ToolLoop
from alpha_agents.agents.backtest_agent import BacktestAgent
from alpha_agents.agents.critic import CriticAgent
from alpha_agents.agents.hypothesis import HypothesisAgent
from alpha_agents.agents.macro import MacroAgent
from alpha_agents.agents.news import NewsAgent
from alpha_agents.agents.regime import RegimeAgent
from alpha_agents.agents.writer import WriterAgent

__all__ = [
    "Agent",
    "BacktestAgent",
    "CriticAgent",
    "HypothesisAgent",
    "MacroAgent",
    "NewsAgent",
    "RegimeAgent",
    "ToolLoop",
    "WriterAgent",
]
