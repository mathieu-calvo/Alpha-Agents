"""Writer agent.

Takes the full `RunState` (macro brief, news digest, hypotheses, backtests,
critiques) and composes a structured `InvestmentMemo`.
"""

from __future__ import annotations

from datetime import date

from alpha_agents.agents.base import Agent
from alpha_agents.providers.base import Message
from alpha_agents.schemas.memo import InvestmentMemo
from alpha_agents.schemas.run_state import RunState


class WriterAgent(Agent):
    """Composes the final investment memo."""

    name = "writer"

    SYSTEM_PROMPT = (
        "You write concise, defensible investment memos for an internal audience. "
        "Ground every claim in the upstream agents' output. Sections should be: "
        "Thesis · Macro Context · Strategy Idea · Backtest Summary · Critic's View · "
        "Recommendation · Key Risks · Watch List. Keep it tight — 400–700 words total."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start")

        context = {
            "question": state.question,
            "universe": state.universe,
            "macro_brief": state.macro_brief.model_dump(mode="json") if state.macro_brief else None,
            "news_digest": state.news_digest.model_dump(mode="json") if state.news_digest else None,
            "hypotheses": [h.model_dump(mode="json") for h in state.hypotheses],
            "backtests": [b.model_dump(mode="json") for b in state.backtests],
            "critiques": [c.model_dump(mode="json") for c in state.critiques],
        }

        memo = self._structured(
            [
                Message(role="system", content=self.SYSTEM_PROMPT),
                Message(role="user", content=(
                    f"Compose the `InvestmentMemo` with as_of={date.today().isoformat()}. "
                    f"Use this context:\n{context}"
                )),
            ],
            InvestmentMemo,
            max_tokens=4000,
        )
        state.memo = memo
        state.record(
            self.name, "artifact", artifact="memo",
            recommendation=memo.recommendation,
            conviction=memo.conviction,
        )
        state.record(self.name, "end")
