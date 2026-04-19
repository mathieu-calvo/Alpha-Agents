"""Multi-agent orchestrator.

The orchestrator is a DAG of specialist agents with a shared `RunState`. Nodes
declare their dependencies; the runner executes independent nodes in parallel
and serialises dependent ones. No free-form agent-to-agent chat — predictable,
observable, easy to eval.
"""

from alpha_agents.orchestrator.graph import (
    Node,
    build_default_pipeline,
    run_pipeline,
)

__all__ = ["Node", "build_default_pipeline", "run_pipeline"]
