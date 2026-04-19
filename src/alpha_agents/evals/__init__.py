"""Agent evaluations.

Three complementary scorers:
- **Trajectory** (`trajectory.py`): did the agents call the right tools in a
  sensible order, within reasonable step budgets?
- **LLM-as-judge** (`judge.py`): rubric-graded qualitative review of the final
  memo by a neutral judge model.
- **Bench** (`bench.py`): runs a golden set across every configured provider
  and aggregates all of the above plus cost / latency.
"""

from alpha_agents.evals.bench import BenchResult, run_bench
from alpha_agents.evals.judge import JudgeScore, judge_memo
from alpha_agents.evals.metrics import aggregate_usage
from alpha_agents.evals.trajectory import TrajectoryScore, score_trajectory

__all__ = [
    "BenchResult",
    "JudgeScore",
    "TrajectoryScore",
    "aggregate_usage",
    "judge_memo",
    "run_bench",
    "score_trajectory",
]
