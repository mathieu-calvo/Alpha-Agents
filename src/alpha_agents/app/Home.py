"""Landing page for the Alpha-Agents Streamlit demo."""

from __future__ import annotations

import streamlit as st

from alpha_agents.providers import list_providers
from alpha_agents.settings import settings

st.set_page_config(
    page_title="Alpha-Agents",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Alpha-Agents")
st.caption(
    "A macro-aware quant strategy co-pilot — multi-agent orchestration across "
    "OpenAI, Anthropic, and Google."
)

left, right = st.columns([2, 1])

with left:
    st.subheader("What this is")
    st.markdown(
        """
Seven specialist agents coordinated by a deterministic DAG:

1. **macro** pulls a FRED snapshot.
2. **news** aggregates market-relevant headlines.
3. **regime** classifies the macro regime (extended thinking).
4. **hypothesis** proposes 2–3 backtestable strategies (extended thinking).
5. **backtest** executes each on yfinance data.
6. **critic** flags overfitting and regime-fit concerns.
7. **writer** composes the final investment memo.

The same pipeline runs on every provider via a Protocol-based abstraction.
        """
    )
    st.subheader("Pages")
    st.markdown(
        "- **Run Pipeline** — interactive end-to-end run with a live trace.\n"
        "- **Provider Bench** — head-to-head quality / cost / latency comparison.\n"
        "- **Eval Explorer** — browse golden scenarios and trajectory scores."
    )

with right:
    st.subheader("Provider status")
    configured = set(list_providers())
    for name in ("openai", "anthropic", "google"):
        icon = "🟢" if name in configured else "⚪"
        st.write(f"{icon} {name.title()}")
    st.caption(f"Default: **{settings.alpha_agents_default_provider}**")
    st.divider()
    st.subheader("Quick links")
    st.markdown(
        "- [README](https://github.com/mathieu-calvo/Alpha-Agents)\n"
        "- [Notebooks](https://github.com/mathieu-calvo/Alpha-Agents/tree/main/notebooks)\n"
        "- [Plan](https://github.com/mathieu-calvo/Alpha-Agents#status)"
    )

st.divider()
st.caption(
    "Built as an AI Engineering portfolio project. "
    "Runs on cached demo data without API keys; plug keys in to run live."
)
