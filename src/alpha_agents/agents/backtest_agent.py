"""Backtest executor.

Runs each hypothesis through the backtest tool and records `BacktestResult`s.
No LLM call needed here — this is a deterministic execution step that the
orchestrator places between hypothesis and critic.
"""

from __future__ import annotations

from datetime import date

from alpha_agents.agents.base import Agent
from alpha_agents.schemas.run_state import RunState
from alpha_agents.schemas.strategy import BacktestResult
from alpha_agents.tools.backtest import BacktestSpec, backtest_strategy

_SUPPORTED_KINDS: set[str] = {"momentum", "trend-ma", "mean-reversion", "buy-hold"}


class BacktestAgent(Agent):
    """Executes hypotheses. Deterministic — does not call the LLM."""

    name = "backtest"

    def run(self, state: RunState) -> None:  # noqa: D401
        state.record(self.name, "start", count=len(state.hypotheses))
        for hyp in state.hypotheses:
            kind: str = hyp.kind if hyp.kind in _SUPPORTED_KINDS else "momentum"
            spec = BacktestSpec(
                universe=hyp.universe,
                start=_coerce_date(hyp.start),
                end=_coerce_date(hyp.end),
                kind=kind,  # type: ignore[arg-type]
                lookback=int(hyp.params.get("lookback", 63)),
                rebalance=int(hyp.params.get("rebalance", 21)),
                top_n=int(hyp.params.get("top_n", 3)),
            )
            state.record(self.name, "tool_call", name="backtest_strategy",
                         arguments=spec.__dict__)
            try:
                raw = backtest_strategy(spec)
                if "error" in raw:
                    state.record(self.name, "tool_result", name="backtest_strategy",
                                 ok=False, error=raw["error"])
                    continue
                state.backtests.append(BacktestResult(
                    hypothesis_name=hyp.name,
                    start=spec.start,
                    end=spec.end,
                    total_return=raw["total_return"],
                    annualized_return=raw["annualized_return"],
                    annualized_vol=raw["annualized_vol"],
                    sharpe=raw["sharpe"],
                    max_drawdown=raw["max_drawdown"],
                    num_trades=raw["num_trades"],
                ))
                state.record(self.name, "tool_result", name="backtest_strategy", ok=True)
            except Exception as exc:  # noqa: BLE001
                state.record(self.name, "tool_result", name="backtest_strategy",
                             ok=False, error=str(exc))
        state.record(self.name, "end", results=len(state.backtests))


def _coerce_date(value: date | str) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))
