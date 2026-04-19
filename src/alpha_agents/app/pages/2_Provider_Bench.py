"""Head-to-head provider benchmark dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from alpha_agents.evals.bench import run_bench
from alpha_agents.evals.golden.loader import load_all
from alpha_agents.providers import list_providers

st.set_page_config(page_title="Provider Bench", page_icon="🧪", layout="wide")
st.title("🧪 Provider Bench")
st.caption("Golden scenarios × every configured provider → quality / cost / latency.")

providers = list_providers()
if len(providers) < 1:
    st.error("Need at least one provider key configured.")
    st.stop()

scenarios = load_all()
with st.sidebar:
    st.header("Benchmark config")
    chosen_scenarios = st.multiselect(
        "Scenarios", [s.id for s in scenarios], default=[s.id for s in scenarios]
    )
    judge_options = ["(skip LLM-as-judge)"] + providers
    judge_choice = st.selectbox("Judge provider", judge_options, index=0)
    thinking_budget = st.slider("Thinking budget (tokens)", 0, 12_000, 3000, 500)
    go = st.button("Run bench", type="primary")

if not go:
    st.info("Configure and click **Run bench**. Runs can take several minutes.")
    st.stop()

judge = None if judge_choice == "(skip LLM-as-judge)" else judge_choice
selected = [s for s in scenarios if s.id in chosen_scenarios]

with st.spinner(f"Running {len(providers)} providers × {len(selected)} scenarios..."):
    report = run_bench(
        providers,
        scenarios=selected,
        judge_provider=judge,  # type: ignore[arg-type]
        thinking_budget=thinking_budget or 0,
    )

df = pd.DataFrame(report.to_records())
st.dataframe(df, use_container_width=True, hide_index=True)

if not df.empty:
    leaderboard = df.groupby("provider").agg(
        judge_overall=("judge_overall", "mean"),
        trajectory_total=("trajectory_total", "mean"),
        cost_usd=("cost_usd", "sum"),
        wall_seconds=("wall_seconds", "mean"),
    ).sort_values("judge_overall", ascending=False, na_position="last")
    st.subheader("Leaderboard")
    st.dataframe(leaderboard, use_container_width=True)

    if df["judge_overall"].notna().any():
        st.subheader("Quality vs cost")
        fig = px.scatter(
            df, x="cost_usd", y="judge_overall",
            color="provider", symbol="scenario",
            hover_data=["recommendation", "trajectory_total", "wall_seconds"],
        )
        st.plotly_chart(fig, use_container_width=True)
