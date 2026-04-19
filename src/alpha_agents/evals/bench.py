"""Head-to-head provider benchmark.

Runs the same golden scenarios through each configured provider and collects:
- trajectory score (deterministic)
- LLM-as-judge score (using a cross-provider judge)
- cost + wall time

Results are plain dicts, ready to drop into a Streamlit table or notebook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from alpha_agents.evals.golden.loader import Scenario, load_all
from alpha_agents.evals.judge import JudgeScore, judge_memo
from alpha_agents.evals.metrics import UsageSummary, aggregate_usage
from alpha_agents.evals.trajectory import TrajectoryScore, score_trajectory
from alpha_agents.orchestrator.graph import build_default_pipeline, run_pipeline
from alpha_agents.providers import ProviderName, get_provider
from alpha_agents.schemas.run_state import RunState


@dataclass
class BenchResult:
    """One (provider, scenario) cell of the benchmark grid."""

    provider: str
    scenario_id: str
    trajectory: TrajectoryScore
    judge: JudgeScore | None
    usage: UsageSummary
    memo_title: str | None = None
    recommendation: str | None = None


@dataclass
class BenchReport:
    results: list[BenchResult] = field(default_factory=list)

    def to_records(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self.results:
            out.append({
                "provider": r.provider,
                "scenario": r.scenario_id,
                "trajectory_total": r.trajectory.total,
                "tool_coverage": r.trajectory.tool_coverage,
                "regime_match": r.trajectory.regime_match,
                "recommendation_match": r.trajectory.recommendation_match,
                "judge_overall": r.judge.overall if r.judge else None,
                "judge_groundedness": r.judge.groundedness if r.judge else None,
                "judge_regime_fit": r.judge.regime_fit if r.judge else None,
                "judge_specificity": r.judge.specificity if r.judge else None,
                "judge_rigor": r.judge.rigor if r.judge else None,
                "judge_clarity": r.judge.clarity if r.judge else None,
                "cost_usd": r.usage.estimated_cost_usd,
                "wall_seconds": r.usage.wall_time_seconds,
                "memo_title": r.memo_title,
                "recommendation": r.recommendation,
            })
        return out


def run_bench(
    providers: list[ProviderName],
    *,
    scenarios: list[Scenario] | None = None,
    judge_provider: ProviderName | None = None,
    thinking_budget: int = 4000,
) -> BenchReport:
    """Run `scenarios` (default: all golden) on each provider.

    `judge_provider` is used to LLM-judge every memo; pick a provider that is
    NOT being benchmarked to keep the judge neutral.
    """
    scenarios = scenarios or load_all()
    judge = get_provider(judge_provider) if judge_provider else None
    report = BenchReport()

    for pname in providers:
        provider = get_provider(pname)
        for scenario in scenarios:
            state = RunState(
                question=scenario.question,
                universe=scenario.universe,
                provider=pname,
            )
            pipeline = build_default_pipeline(provider, thinking_budget=thinking_budget)
            try:
                run_pipeline(pipeline, state)
            except Exception as exc:  # noqa: BLE001
                state.record("bench", "end", error=str(exc))

            traj = score_trajectory(state, scenario)
            judge_score: JudgeScore | None = None
            if judge and state.memo:
                context = _context_for_judge(state)
                try:
                    judge_score = judge_memo(state.memo, context, judge=judge)
                except Exception:  # noqa: BLE001
                    judge_score = None
            usage = aggregate_usage(state, provider)

            report.results.append(BenchResult(
                provider=pname,
                scenario_id=scenario.id,
                trajectory=traj,
                judge=judge_score,
                usage=usage,
                memo_title=state.memo.title if state.memo else None,
                recommendation=state.memo.recommendation if state.memo else None,
            ))

    return report


def _context_for_judge(state: RunState) -> str:
    parts: list[str] = []
    if state.macro_brief:
        parts.append(f"Macro brief:\n{state.macro_brief.model_dump_json(indent=2)}")
    if state.news_digest:
        parts.append(f"News digest:\n{state.news_digest.model_dump_json(indent=2)}")
    if state.backtests:
        parts.append(
            "Backtests:\n"
            + "\n".join(b.model_dump_json() for b in state.backtests)
        )
    return "\n\n".join(parts)


__all__ = ["BenchResult", "BenchReport", "run_bench"]
