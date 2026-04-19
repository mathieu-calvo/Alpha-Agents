"""Score a run's trajectory against a golden scenario.

The idea: did the agents call the right tools, in a reasonable order, within a
step budget? Deterministic scoring — no LLM involved.
"""

from __future__ import annotations

from dataclasses import dataclass

from alpha_agents.evals.golden.loader import Scenario
from alpha_agents.schemas.run_state import RunState


@dataclass
class TrajectoryScore:
    """Trajectory evaluation result, all in [0, 1] unless noted."""

    tool_coverage: float           # fraction of expected tools actually called
    step_budget_hit: bool          # stayed under `max_trajectory_steps`
    regime_match: bool             # final regime label was one of the expected options
    recommendation_match: bool     # memo recommendation fits scenario bias
    num_events: int
    missing_tools: list[str]

    @property
    def total(self) -> float:
        parts = [
            self.tool_coverage,
            1.0 if self.step_budget_hit else 0.0,
            1.0 if self.regime_match else 0.0,
            1.0 if self.recommendation_match else 0.0,
        ]
        return sum(parts) / len(parts)


_BIAS_TO_RECS: dict[str, set[str]] = {
    "bullish": {"buy", "overweight"},
    "bearish": {"underweight", "avoid"},
    "defensive": {"neutral", "underweight"},
    "neutral": {"neutral"},
    "any": {"buy", "overweight", "neutral", "underweight", "avoid"},
}


def score_trajectory(state: RunState, scenario: Scenario) -> TrajectoryScore:
    """Deterministic trajectory scoring — no LLM calls."""
    called = {ev.payload.get("name") for ev in state.events if ev.kind == "tool_call"}
    expected = set(scenario.expected.expected_tools)
    missing = sorted(expected - called)
    coverage = 1.0 - (len(missing) / len(expected)) if expected else 1.0

    regime_match = (
        state.macro_brief is not None
        and state.macro_brief.regime in scenario.expected.regime_options
    ) if scenario.expected.regime_options else True

    accepted = _BIAS_TO_RECS[scenario.expected.recommendation_bias]
    rec_match = state.memo is not None and state.memo.recommendation in accepted

    return TrajectoryScore(
        tool_coverage=coverage,
        step_budget_hit=len(state.events) <= scenario.expected.max_trajectory_steps,
        regime_match=regime_match,
        recommendation_match=rec_match,
        num_events=len(state.events),
        missing_tools=missing,
    )
