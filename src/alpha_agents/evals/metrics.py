"""Usage / cost / latency aggregation across a run."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from alpha_agents.providers.base import LLMProvider, Usage
from alpha_agents.schemas.run_state import RunState


@dataclass
class UsageSummary:
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cached_input_tokens: int
    estimated_cost_usd: float
    wall_time_seconds: float


def aggregate_usage(
    state: RunState,
    provider: LLMProvider,
    model_hint: str | None = None,
) -> UsageSummary:
    """Roll up token counts, cost, and wall time from a completed run.

    Per-call usage would be more precise; we approximate from the state's
    events plus a final `Usage` object if present on the last event.
    """
    # In practice agents don't currently store per-call usage on events,
    # so this is a rough aggregate from a single Usage blob. When agents
    # grow to emit per-step Usage, this function is the aggregation point.
    total = Usage()
    for ev in state.events:
        raw = ev.payload.get("usage")
        if isinstance(raw, dict):
            total.input_tokens += int(raw.get("input_tokens", 0))
            total.output_tokens += int(raw.get("output_tokens", 0))
            total.thinking_tokens = (total.thinking_tokens or 0) + int(
                raw.get("thinking_tokens") or 0
            )
            total.cached_input_tokens = (total.cached_input_tokens or 0) + int(
                raw.get("cached_input_tokens") or 0
            )

    model = model_hint or provider.default_model("standard")  # type: ignore[arg-type]
    cost = provider.estimate_cost_usd(total, model)

    end = state.ended_at or datetime.utcnow()
    wall = (end - state.started_at).total_seconds()

    return UsageSummary(
        input_tokens=total.input_tokens,
        output_tokens=total.output_tokens,
        thinking_tokens=total.thinking_tokens or 0,
        cached_input_tokens=total.cached_input_tokens or 0,
        estimated_cost_usd=cost,
        wall_time_seconds=wall,
    )
