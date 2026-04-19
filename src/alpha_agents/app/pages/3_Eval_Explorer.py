"""Browse golden scenarios and inspect trajectory scoring."""

from __future__ import annotations

import streamlit as st

from alpha_agents.evals.golden.loader import load_all

st.set_page_config(page_title="Eval Explorer", page_icon="🔎", layout="wide")
st.title("🔎 Eval Explorer")
st.caption("Every golden scenario + its expected outcomes.")

scenarios = load_all()
if not scenarios:
    st.warning("No golden scenarios found under `src/alpha_agents/evals/golden/`.")
    st.stop()

for s in scenarios:
    with st.expander(f"**{s.id}** — {s.question}", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Universe:**", ", ".join(s.universe) or "—")
            st.write("**As of:**", s.as_of or "n/a")
        with col2:
            st.write("**Expected regime options:**")
            for r in s.expected.regime_options:
                st.write(f"- {r}")
            st.write("**Expected tools:**")
            for t in s.expected.expected_tools:
                st.write(f"- `{t}`")
            st.write(f"**Recommendation bias:** `{s.expected.recommendation_bias}`")
            st.write(f"**Step budget:** {s.expected.max_trajectory_steps}")

st.info(
    "Use **Provider Bench** to run a live benchmark; use the `06_agent_evaluations` "
    "notebook for a walkthrough of the scoring logic."
)
