"""Critic agent.

Reviews each (hypothesis, backtest) pair for overfitting, regime-fit,
and data issues. Emits a `CriticReview` per hypothesis.
"""

from __future__ import annotations

from pydantic import BaseModel

from alpha_agents.agents.base import Agent
from alpha_agents.providers.base import Message
from alpha_agents.schemas.run_state import RunState
from alpha_agents.schemas.strategy import CriticReview


class CriticList(BaseModel):
    reviews: list[CriticReview]


class CriticAgent(Agent):
    """Independent skeptic. Flags overfitting risk and regime-fit concerns."""

    name = "critic"

    SYSTEM_PROMPT = (
        "You are a skeptical quant researcher. You have NOT met the strategist "
        "who proposed these hypotheses. Review each (hypothesis, backtest) pair and "
        "call out concerns: overfitting risk, look-ahead bias, regime-fit "
        "mismatches, survivorship, tiny sample sizes, unrealistic Sharpe. "
        "Suggest concrete robustness tests. Be concise and specific."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start")
        if not state.hypotheses or not state.backtests:
            state.record(self.name, "end", skipped="no backtests to review")
            return

        prompt = (
            f"Macro brief regime: {state.macro_brief.regime if state.macro_brief else 'n/a'}\n\n"
            f"Hypotheses:\n{[h.model_dump(mode='json') for h in state.hypotheses]}\n\n"
            f"Backtests:\n{[b.model_dump(mode='json') for b in state.backtests]}\n\n"
            "Produce one `CriticReview` per hypothesis (match by name)."
        )
        result = self._structured(
            [Message(role="system", content=self.SYSTEM_PROMPT),
             Message(role="user", content=prompt)],
            CriticList,
            max_tokens=3000,
        )
        state.critiques = result.reviews
        state.record(self.name, "artifact", artifact="critiques", count=len(result.reviews))
        state.record(self.name, "end")
