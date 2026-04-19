# Alpha-Agents

**A macro-aware quant strategy co-pilot built as a multi-agent system across the three major LLM providers (OpenAI, Anthropic, Google).**

Alpha-Agents is a portfolio project that demonstrates production-leaning agentic-AI patterns anchored on a real financial-markets workflow:

1. **Macro / news intelligence** specialists monitor economic data, news, and policy signals.
2. A **regime synthesizer** (extended-thinking model) classifies the current market regime.
3. A **hypothesis agent** (extended-thinking model) proposes testable trading strategies.
4. A **backtest agent** runs each on historical data; a **critic** flags overfitting.
5. A **report writer** produces a structured investment memo.

The same pipeline runs on **OpenAI**, **Anthropic**, and **Google Gemini** via a swappable provider abstraction, and a benchmark harness compares their output quality, cost, and latency on a golden set of macro scenarios.

---

## What this project demonstrates

| Capability | Where |
|---|---|
| Provider-agnostic agent design (Protocol-based abstraction) | `src/alpha_agents/providers/` + notebook 01 |
| Native tool use / function calling across 3 providers | notebook 02 |
| **MCP servers** for market-data tools (cross-provider interop) | `src/alpha_agents/mcp_servers/` + notebook 03 |
| **Multi-agent orchestration** (DAG of specialists + orchestrator) | `src/alpha_agents/orchestrator/` + notebook 04 |
| **Extended thinking** / reasoning models | `regime.py`, `hypothesis.py` + notebook 05 |
| **Agent evaluations** (trajectory + LLM-as-judge + golden sets) | `src/alpha_agents/evals/` + notebook 06 |
| Head-to-head provider benchmark | `evals/bench.py` + notebook 07 |
| End-to-end case study (COVID 2020 regime replay) | notebook 08 |

---

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/mathieu-calvo/Alpha-Agents.git
cd Alpha-Agents
pip install -e ".[dev]"

# 2. Configure keys
cp .env.example .env
# edit .env — at minimum one LLM provider key + FRED_API_KEY (free)

# 3. Run the notebooks
jupyter lab notebooks/

# 4. Or launch the Streamlit demo (works on cached data without keys)
streamlit run src/alpha_agents/app/Home.py
```

Supported Python: 3.11+.

---

## Repository layout

```
src/alpha_agents/
├── providers/      # LLMProvider Protocol + OpenAI/Anthropic/Google adapters
├── schemas/        # Pydantic models (MacroBrief, Hypothesis, InvestmentMemo, …)
├── tools/          # Pure-Python tools (yfinance, FRED, news, SEC, backtest)
├── mcp_servers/    # Same tools re-exposed as MCP servers
├── agents/         # Specialists: macro, news, regime, hypothesis, backtest, critic, writer
├── orchestrator/   # DAG + shared run state
├── memory/         # Short-term scratchpad + long-term SQLite store
├── evals/          # Trajectory evals, LLM-as-judge, bench runner, golden scenarios
└── app/            # Streamlit pages
notebooks/          # 8 pedagogical walkthroughs (01 → 08)
tests/              # pytest suite
data/
├── golden/         # Labeled scenarios
└── samples/        # Cached demo data (offline-friendly)
```

---

## Design principles

- **Tools live once, surface twice.** Each market-data tool is a plain Python function (unit-testable), automatically wrapped for both provider-native function calling and MCP-server exposure.
- **Evals first.** Every agent iteration is measured against a golden set before it ships. Trajectory scoring + LLM-as-judge rubrics are built in.
- **Structured, not free-form.** The orchestrator is a deterministic DAG, not a chat-between-agents free-for-all. Predictable, observable, easy to evaluate.
- **Cost-aware.** Reasoning models (Opus 4.7, o-series, Gemini Thinking) are reserved for regime & hypothesis steps; smaller models handle the routine work.
- **Offline-friendly.** Cached API responses ship with the repo so notebooks and the Streamlit demo work without API keys.

---

## Provider matrix

| Provider | SDK | Reasoning mode | MCP client |
|---|---|---|---|
| OpenAI | `openai`, `openai-agents` | `reasoning_effort` (o-series / GPT-5) | Responses API |
| Anthropic | `anthropic`, `claude-agent-sdk` | `thinking` (budget_tokens) | Claude Agent SDK |
| Google | `google-genai` | `thinking_config` (Gemini 2.5+ / 3) | Vertex / genai |

All three are exercised in every notebook where applicable.

---

## Status

🚧 Active development. See [plan](C:\Users\mathi\.claude\plans\transient-weaving-mango.md) for the build order.

## License

MIT — see [LICENSE](LICENSE).
