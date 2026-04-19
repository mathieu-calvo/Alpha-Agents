"""Eval harness smoke tests."""

from __future__ import annotations

from datetime import date

from alpha_agents.evals.golden.loader import load_all, load_one
from alpha_agents.evals.trajectory import score_trajectory
from alpha_agents.schemas import (
    InvestmentMemo,
    MacroBrief,
    MacroIndicator,
    MemoSection,
    RunState,
)


def test_golden_set_loads() -> None:
    scenarios = load_all()
    assert {s.id for s in scenarios} >= {"covid-2020", "soft-landing-2024", "stagflation-1974"}


def test_load_one_known() -> None:
    assert load_one("covid-2020").expected.recommendation_bias == "defensive"


def test_trajectory_scores_all_four_components() -> None:
    scenario = load_one("covid-2020")
    state = RunState(question=scenario.question, universe=scenario.universe)

    # simulate a well-behaved run
    for tool_name in scenario.expected.expected_tools:
        state.record("fake", "tool_call", name=tool_name)
    state.macro_brief = MacroBrief(
        regime="risk-off-recession",
        confidence=0.8,
        indicators=[MacroIndicator(
            series_id="VIXCLS", label="VIX",
            latest_value=65.0, latest_date=date(2020, 4, 1),
        )],
        summary="Crisis.",
        as_of=date(2020, 4, 1),
    )
    state.memo = InvestmentMemo(
        title="Defensive",
        as_of=date(2020, 4, 1),
        regime="risk-off-recession",
        thesis="Defensive tilt.",
        recommendation="underweight",
        conviction=0.7,
        sections=[MemoSection(heading="Thesis", body="Short body.")],
        key_risks=["rebound"],
    )
    score = score_trajectory(state, scenario)
    assert score.tool_coverage == 1.0
    assert score.regime_match is True
    assert score.recommendation_match is True
    assert score.step_budget_hit is True
    assert score.total == 1.0


def test_trajectory_penalizes_missing_tools() -> None:
    scenario = load_one("covid-2020")
    state = RunState(question=scenario.question, universe=scenario.universe)
    # only one of three expected tools called
    state.record("fake", "tool_call", name=scenario.expected.expected_tools[0])
    score = score_trajectory(state, scenario)
    assert score.tool_coverage < 1.0
    assert score.missing_tools  # non-empty
