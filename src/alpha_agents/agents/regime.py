"""Regime synthesizer.

Consumes the macro indicators + news digest and classifies the market regime.
Uses extended thinking (Claude `thinking`, o-series `reasoning_effort`,
Gemini `thinking_config`) — regime classification benefits from deliberation.
"""

from __future__ import annotations

from datetime import date

from alpha_agents.agents.base import Agent
from alpha_agents.providers.base import Message
from alpha_agents.schemas.macro import MacroBrief, MacroIndicator
from alpha_agents.schemas.run_state import RunState


class RegimeAgent(Agent):
    """Classifies the current macro regime from indicators + news."""

    name = "regime"

    SYSTEM_PROMPT = (
        "You are a senior macro strategist. Given a set of macro indicators and a "
        "news digest, classify the current market regime (one of: "
        "risk-on-expansion, risk-on-late-cycle, risk-off-contraction, "
        "risk-off-recession, stagflation, disinflation, crisis, transition). "
        "Ground every claim in the indicators — quote the figures. Be explicit "
        "about confidence (0..1) and call out the two or three scenarios most "
        "likely to invalidate your classification."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start")

        indicators = _indicators_from_events(state)
        indicators_text = "\n".join(_fmt_indicator(i) for i in indicators)
        digest_text = state.news_digest.model_dump_json(indent=2) if state.news_digest else "{}"

        brief = self._structured(
            [
                Message(role="system", content=self.SYSTEM_PROMPT),
                Message(role="user", content=(
                    f"Research question: {state.question}\n\n"
                    f"Macro indicators:\n{indicators_text}\n\n"
                    f"News digest (JSON):\n{digest_text}\n\n"
                    f"Produce a `MacroBrief` with as_of={date.today().isoformat()}."
                )),
            ],
            MacroBrief,
            max_tokens=3500,
        )
        state.macro_brief = brief
        state.record(self.name, "artifact",
                     artifact="macro_brief",
                     regime=brief.regime,
                     confidence=brief.confidence)
        state.record(self.name, "end")


def _indicators_from_events(state: RunState) -> list[MacroIndicator]:
    for ev in reversed(state.events):
        if ev.kind == "artifact" and ev.payload.get("artifact") == "indicators":
            return [MacroIndicator.model_validate(p) for p in ev.payload.get("payload", [])]
    return []


def _fmt_indicator(i: MacroIndicator) -> str:
    chunks = [f"- {i.label} ({i.series_id}): {i.latest_value:.2f} as of {i.latest_date}"]
    if i.change_1m is not None:
        chunks.append(f"1m: {i.change_1m:+.2%}")
    if i.change_3m is not None:
        chunks.append(f"3m: {i.change_3m:+.2%}")
    if i.change_1y is not None:
        chunks.append(f"1y: {i.change_1y:+.2%}")
    return " · ".join(chunks)
