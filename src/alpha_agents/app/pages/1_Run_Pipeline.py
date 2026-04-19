"""Interactive end-to-end pipeline run with live trajectory."""

from __future__ import annotations

import streamlit as st

from alpha_agents.orchestrator import build_default_pipeline, run_pipeline
from alpha_agents.providers import get_provider, list_providers
from alpha_agents.schemas.run_state import RunState

st.set_page_config(page_title="Run Pipeline", page_icon="▶️", layout="wide")
st.title("▶️ Run Pipeline")
st.caption("Pick a provider and question; watch the DAG execute in real time.")

providers = list_providers()
if not providers:
    st.error(
        "No provider API keys found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, "
        "or GOOGLE_API_KEY in your environment."
    )
    st.stop()

with st.sidebar:
    st.header("Inputs")
    provider_name = st.selectbox("Provider", providers, index=0)
    question = st.text_area(
        "Research question",
        value="Propose a defensive US-equity strategy given current macro conditions.",
        height=100,
    )
    universe = st.text_input(
        "Universe (comma-separated tickers)",
        value="JNJ, PG, KO, WMT, PFE, AAPL, MSFT",
    )
    thinking_budget = st.slider("Thinking budget (tokens)", 0, 20_000, 4000, 500)
    run_clicked = st.button("Run pipeline", type="primary")

if not run_clicked:
    st.info("Configure inputs in the sidebar and click **Run pipeline**.")
    st.stop()

tickers = [t.strip().upper() for t in universe.split(",") if t.strip()]
provider = get_provider(provider_name)
state = RunState(question=question, universe=tickers, provider=provider_name)
pipeline = build_default_pipeline(provider, thinking_budget=thinking_budget or None)

status_slot = st.empty()
trace_slot = st.empty()


def on_event(state: RunState, node_name: str) -> None:
    status_slot.success(f"✔ {node_name} complete ({len(state.events)} events)")
    trace_slot.dataframe(
        [{"agent": ev.agent, "kind": ev.kind, "payload_keys": list(ev.payload)[:3]}
         for ev in state.events[-30:]],
        hide_index=True,
        use_container_width=True,
    )


with st.spinner("Running pipeline..."):
    run_pipeline(pipeline, state, on_event=on_event)

st.divider()

col_a, col_b = st.columns([3, 2])
with col_a:
    st.subheader("📝 Investment memo")
    if state.memo:
        st.markdown(f"### {state.memo.title}")
        st.markdown(
            f"**Recommendation:** `{state.memo.recommendation}`  ·  "
            f"**Conviction:** {state.memo.conviction:.0%}  ·  "
            f"**Regime:** {state.memo.regime}"
        )
        st.markdown(f"**Thesis.** {state.memo.thesis}")
        for section in state.memo.sections:
            st.markdown(f"#### {section.heading}")
            st.write(section.body)
        if state.memo.key_risks:
            st.markdown("**Key risks:** " + "; ".join(state.memo.key_risks))
    else:
        st.warning("Pipeline did not produce a memo.")

with col_b:
    st.subheader("📊 Backtests")
    for bt in state.backtests:
        st.metric(
            label=f"{bt.hypothesis_name} — Sharpe",
            value=f"{bt.sharpe:.2f}",
            delta=f"{bt.annualized_return:.1%} ann.",
        )
        st.caption(
            f"Vol {bt.annualized_vol:.1%} · Max DD {bt.max_drawdown:.1%} "
            f"· {bt.num_trades} observations"
        )
    st.subheader("🧭 Macro brief")
    if state.macro_brief:
        st.write(f"**Regime:** {state.macro_brief.regime} "
                 f"(confidence {state.macro_brief.confidence:.0%})")
        st.write(state.macro_brief.summary)

st.divider()
with st.expander("Full trajectory"):
    st.dataframe(
        [{"timestamp": str(ev.timestamp), "agent": ev.agent,
          "kind": ev.kind, "payload": ev.payload} for ev in state.events],
        use_container_width=True,
        hide_index=True,
    )
