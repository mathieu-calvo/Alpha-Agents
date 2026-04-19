"""Shared state threaded through the orchestrator DAG.

Each specialist reads the state, produces its typed artifact, and writes it back.
Events (`AgentEvent`) give the UI and eval harness a trajectory to score.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from alpha_agents.schemas.macro import MacroBrief
from alpha_agents.schemas.memo import InvestmentMemo
from alpha_agents.schemas.news import NewsDigest
from alpha_agents.schemas.strategy import BacktestResult, CriticReview, Hypothesis

RunStatus = Literal["pending", "running", "completed", "failed"]


class AgentEvent(BaseModel):
    """One step in the trajectory — used for live UI + eval scoring."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent: str
    kind: Literal["start", "tool_call", "tool_result", "thinking", "text", "artifact", "end"]
    payload: dict[str, Any] = Field(default_factory=dict)


class RunState(BaseModel):
    """Everything a run produces. Passed by reference through the DAG."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    question: str
    universe: list[str] = Field(default_factory=list)
    provider: str = "anthropic"
    status: RunStatus = "pending"

    macro_brief: MacroBrief | None = None
    news_digest: NewsDigest | None = None
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    backtests: list[BacktestResult] = Field(default_factory=list)
    critiques: list[CriticReview] = Field(default_factory=list)
    memo: InvestmentMemo | None = None

    events: list[AgentEvent] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    ended_at: datetime | None = None

    def record(self, agent: str, kind: str, **payload: Any) -> None:
        """Append a trajectory event."""
        self.events.append(AgentEvent(agent=agent, kind=kind, payload=payload))  # type: ignore[arg-type]
