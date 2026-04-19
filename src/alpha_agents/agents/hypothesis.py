"""Hypothesis agent.

Given a macro brief + universe + research question, proposes 2–3 testable
trading hypotheses. Uses extended thinking — this is the creative,
regime-fit-reasoning step where deeper deliberation pays off.
"""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import BaseModel

from alpha_agents.agents.base import Agent
from alpha_agents.providers.base import Message
from alpha_agents.schemas.run_state import RunState
from alpha_agents.schemas.strategy import Hypothesis


class HypothesisList(BaseModel):
    hypotheses: list[Hypothesis]


class HypothesisAgent(Agent):
    """Proposes 2–3 macro-fit, backtestable strategies."""

    name = "hypothesis"

    SYSTEM_PROMPT = (
        "You are a quant portfolio manager. Given the macro regime and a universe "
        "of tradable assets, propose 2–3 trading hypotheses that fit the regime. "
        "Each hypothesis must be (a) genuinely testable on daily OHLCV data and "
        "(b) explicitly grounded in the macro brief. Prefer classic, well-known "
        "strategy kinds — momentum, trend-ma, mean-reversion, buy-hold — because "
        "those are the ones the backtest engine supports today."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start")
        if state.macro_brief is None:
            raise RuntimeError("HypothesisAgent requires a macro_brief on state.")

        today = date.today()
        start_default = today.replace(year=today.year - 3)
        prompt = (
            f"Research question: {state.question}\n"
            f"Universe: {', '.join(state.universe) or '(use the brief to pick one)'}\n\n"
            f"Macro brief:\n{state.macro_brief.model_dump_json(indent=2)}\n\n"
            f"Propose 2–3 hypotheses. For each, set start={start_default.isoformat()} "
            f"and end={today.isoformat()} unless the macro brief argues for a "
            f"different window. Only use `kind` values supported by the backtester."
        )

        result = self._structured(
            [Message(role="system", content=self.SYSTEM_PROMPT),
             Message(role="user", content=prompt)],
            HypothesisList,
            max_tokens=4000,
        )
        state.hypotheses = result.hypotheses
        state.record(
            self.name, "artifact",
            artifact="hypotheses",
            count=len(result.hypotheses),
            names=[h.name for h in result.hypotheses],
        )
        state.record(self.name, "end")


def _default_window() -> tuple[date, date]:
    end = date.today()
    return end - timedelta(days=365 * 3), end
