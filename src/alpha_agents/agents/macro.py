"""Macro data-gathering specialist.

Uses tools to pull a FRED snapshot, then emits a list of `MacroIndicator`
artifacts that the regime synthesizer consumes. Does not classify regime —
that's the regime agent's job.
"""

from __future__ import annotations

from datetime import date

from alpha_agents.agents.base import Agent, ToolLoop
from alpha_agents.providers.base import Message
from alpha_agents.schemas.macro import MacroIndicator
from alpha_agents.schemas.run_state import RunState
from alpha_agents.tools.registry import get_tool


class MacroAgent(Agent):
    """Gathers macro indicators; does not interpret them."""

    name = "macro"

    SYSTEM_PROMPT = (
        "You are a macro data analyst. Your job is to pull a current macro snapshot "
        "using the `macro_snapshot` tool and nothing else. Do NOT classify regime; "
        "another specialist will handle that. When you are done, stop."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start", question=state.question)

        # Data fetching is deterministic — call the tool directly rather than
        # spending tokens to have the LLM call a single tool. We still go
        # through the ToolLoop to prove the pattern works.
        loop = ToolLoop(
            self.provider,
            tools=[get_tool("macro_snapshot")],
            max_steps=2,
            model_tier="fast",
        )
        loop.run(
            [
                Message(role="system", content=self.SYSTEM_PROMPT),
                Message(role="user", content=(
                    "Call `macro_snapshot` once and briefly acknowledge the result. "
                    "The downstream regime agent will interpret it."
                )),
            ],
            state,
            self.name,
        )

        # Pull the tool result from the recorded trajectory and validate it.
        snapshot = _last_successful_tool_result(state, "macro_snapshot")
        if snapshot is None:
            snapshot = get_tool("macro_snapshot").fn()  # fallback direct call

        indicators: list[MacroIndicator] = []
        for raw in snapshot.get("indicators", []):
            if "error" in raw:
                continue
            try:
                indicators.append(MacroIndicator(
                    series_id=raw["series_id"],
                    label=raw["label"],
                    latest_value=raw["latest_value"],
                    latest_date=date.fromisoformat(raw["latest_date"]),
                    change_1m=raw.get("change_1m"),
                    change_3m=raw.get("change_3m"),
                    change_1y=raw.get("change_1y"),
                    source=raw.get("source", "FRED"),
                ))
            except (KeyError, ValueError):
                continue

        # Stash indicators on state via a temporary slot the regime agent reads.
        # We don't have a MacroBrief yet (regime agent will produce one), so we
        # record the raw indicators as an event.
        state.record(
            self.name, "artifact", artifact="indicators",
            count=len(indicators),
            payload=[i.model_dump(mode="json") for i in indicators],
        )
        state.record(self.name, "end")


def _last_successful_tool_result(state: RunState, tool_name: str) -> dict | None:
    for ev in reversed(state.events):
        if ev.kind == "tool_result" and ev.payload.get("name") == tool_name and ev.payload.get("ok"):
            # Tool result isn't stored on the event — re-run is cheap and deterministic.
            from alpha_agents.tools.registry import get_tool
            return get_tool(tool_name).fn()
    return None
