"""DAG orchestration.

Each `Node` wraps an `Agent` and declares which other nodes must run before it.
`run_pipeline` walks the dependency graph, running independent nodes in
parallel threads (agents are mostly I/O-bound — LLM + HTTP calls).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from alpha_agents.agents import (
    Agent,
    BacktestAgent,
    CriticAgent,
    HypothesisAgent,
    MacroAgent,
    NewsAgent,
    RegimeAgent,
    WriterAgent,
)
from alpha_agents.providers.base import LLMProvider
from alpha_agents.schemas.run_state import RunState


@dataclass
class Node:
    """One vertex in the pipeline DAG."""

    name: str
    agent: Agent
    depends_on: list[str] = field(default_factory=list)


# --- default pipeline ------------------------------------------------------


def build_default_pipeline(
    provider: LLMProvider,
    *,
    thinking_budget: int = 8000,
) -> list[Node]:
    """Assemble the seven-specialist pipeline.

    `macro` and `news` run in parallel; `regime` waits for both; `hypothesis`
    waits for `regime`; the rest is a linear tail.
    """
    return [
        Node("macro", MacroAgent(provider, model_tier="fast")),
        Node("news", NewsAgent(provider, model_tier="fast")),
        Node(
            "regime",
            RegimeAgent(provider, thinking_budget=thinking_budget),
            depends_on=["macro", "news"],
        ),
        Node(
            "hypothesis",
            HypothesisAgent(provider, thinking_budget=thinking_budget),
            depends_on=["regime"],
        ),
        Node("backtest", BacktestAgent(provider), depends_on=["hypothesis"]),
        Node("critic", CriticAgent(provider, model_tier="standard"),
             depends_on=["backtest"]),
        Node("writer", WriterAgent(provider, model_tier="standard"),
             depends_on=["critic"]),
    ]


# --- runner ----------------------------------------------------------------


def run_pipeline(
    nodes: list[Node],
    state: RunState,
    *,
    on_event: Callable[[RunState, str], None] | None = None,
    max_parallel: int = 4,
) -> RunState:
    """Execute `nodes` over `state`, respecting dependencies.

    `on_event` is called after each node completes — useful for streaming
    progress to a Streamlit UI.
    """
    state.status = "running"
    remaining: dict[str, Node] = {n.name: n for n in nodes}
    completed: set[str] = set()

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        while remaining:
            ready = [
                n for n in remaining.values()
                if all(dep in completed for dep in n.depends_on)
            ]
            if not ready:
                raise RuntimeError(
                    f"pipeline stuck — unresolved deps in {list(remaining)}"
                )
            futures = {pool.submit(_run_node, n, state): n for n in ready}
            wait(futures)
            for fut, node in futures.items():
                exc = fut.exception()
                if exc:
                    state.status = "failed"
                    state.record("orchestrator", "end", node=node.name, error=str(exc))
                    raise exc
                completed.add(node.name)
                remaining.pop(node.name, None)
                if on_event:
                    on_event(state, node.name)

    state.status = "completed"
    state.ended_at = datetime.utcnow()
    return state


def _run_node(node: Node, state: RunState) -> None:
    node.agent.run(state)
