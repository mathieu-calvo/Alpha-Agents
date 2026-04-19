# Alpha-Agents — Architecture & Technology Decisions

This document records the architectural decisions made while building
Alpha-Agents, a macro-aware quant strategy co-pilot built as a multi-agent
system across OpenAI, Anthropic, and Google. Each section describes
**what** was chosen and — more importantly — **why** that choice was made
for *this* project. The goal is to give a future maintainer (or a future
me) enough context to extend the system confidently or re-evaluate a
decision when requirements change.

---

## 1. Project goals and constraints

Alpha-Agents is an **AI Engineering portfolio project** anchored on a
financial-markets workflow. A team of specialist agents (macro, news,
regime, hypothesis, backtest, critic, writer) produces an investment memo
from a ticker universe + research question. The same pipeline runs on all
three major LLM providers via a swappable abstraction, and a benchmark
harness compares them head-to-head.

Concrete goals:

- Demonstrate **all four SOTA agentic-AI techniques** that currently
  matter in job interviews: MCP servers, multi-agent orchestration,
  extended thinking, and agent evaluations.
- Run on **OpenAI, Anthropic, and Google** via one clean abstraction. No
  provider-specific leakage into agent code.
- Be **free or nearly free** to run. Most agents use small/fast models;
  reasoning models are reserved for two specific steps. Cached API
  responses ship with the repo so notebooks and the demo work offline.
- Prioritize **observability and evaluability** over flashy agent
  autonomy. A deterministic DAG beats free-form agent-to-agent chat for
  anything you want to debug, evaluate, or gate on.
- Ship a **pedagogical notebook series** (01 → 08) that a recruiter or
  fellow engineer can read top-to-bottom and come away understanding
  both the *code* and the *why*.
- Mirror the reference architecture established in **Portfolio-Simulator**
  (Protocol-based providers, Pydantic contracts, pure services layer,
  Streamlit front-end) so the portfolio reads consistently.

These constraints shape every decision below: one-developer scope,
local-first, cloud-optional, cost-disciplined, and optimized for
evaluability.

---

## 2. Language and build system

### Python 3.11+

**Why Python.** Every relevant LLM SDK (`openai`, `anthropic`,
`google-genai`) is Python-first. MCP's reference server SDK is Python.
Streamlit, pandas, yfinance, FRED — all Python. The agent-building
ecosystem lives here; fighting it in another language is a multi-year
detour for zero gain.

**Why 3.11+.** Modern typing (`str | None`, PEP 604, `typing.Protocol`
with `runtime_checkable`) is cleaner in 3.10+, and `Literal` narrowing
plus `TypedDict` ergonomics matter for the Protocol-based provider
abstraction at the core of this project. Pinned `>=3.11` in
`pyproject.toml`.

### Hatchling + `pyproject.toml` (PEP 621)

**Why hatchling.** Default modern Python build backend, zero
boilerplate, plays well with `pip install -e .`. Poetry was considered
and rejected — a `poetry.lock` would be a second source of truth next to
`pyproject.toml`'s dependencies, and Streamlit Community Cloud installs
via `pip` anyway.

### `src/` layout

`src/alpha_agents/` rather than a flat `alpha_agents/` at the root. The
`src/` layout forces you to install the package before importing it,
which catches "works on my machine because of CWD" bugs a flat layout
lets through. `pip install -e .` + `pytest` picks everything up with no
`sys.path` hacks.

### Optional extras: `[dev]` only (for now)

- `[dev]` — pytest, pytest-asyncio, pytest-cov, ruff, mypy, jupyter,
  nbformat, nbconvert.

The base dependencies pull in everything the app + notebooks need
(streamlit, plotly, yfinance, etc.). A Streamlit Cloud deploy just runs
`pip install -e .` — no extras needed. `[dev]` exists so CI and
contributors don't drag jupyter into a production-style install.

---

## 3. Provider abstraction — Protocol, not SDK inheritance

This is the most load-bearing decision in the project. Every agent
depends on `LLMProvider` — a `@runtime_checkable` `Protocol` defined in
`src/alpha_agents/providers/base.py`:

```python
@runtime_checkable
class LLMProvider(Protocol):
    name: str
    thinking_budget: int | None
    def default_model(self, tier: ModelTier = "standard") -> str: ...
    def chat(self, messages, *, model=None, temperature=0.7, max_tokens=1024) -> ChatResponse: ...
    def chat_with_tools(self, messages, tools, *, ...) -> ChatResponse: ...
    def stream(self, messages, *, tools=None, ...) -> Iterator[StreamEvent]: ...
    def with_thinking(self, budget_tokens: int) -> LLMProvider: ...
    def estimate_cost_usd(self, usage: Usage, model: str) -> float: ...
```

Three concrete adapters implement it:

- `openai_provider.py` — `openai.OpenAI` + Responses-style tools.
  Reasoning mode via `reasoning_effort`. Model tiers: `gpt-5-mini` /
  `gpt-5` / `o4-mini`.
- `anthropic_provider.py` — `anthropic.Anthropic`. Reasoning mode via
  `thinking={"type":"enabled","budget_tokens":...}`. Model tiers:
  `claude-haiku-4-5-20251001` / `claude-sonnet-4-6` / `claude-opus-4-7`.
- `google_provider.py` — `google.genai` SDK. Reasoning mode via
  `types.ThinkingConfig(thinking_budget=..., include_thoughts=True)`.
  Model tiers: `gemini-2.5-flash` / `gemini-2.5-pro` / `gemini-3-pro`.

**Why a Protocol, not an ABC.** Duck-typing with `@runtime_checkable`
keeps the three adapters decoupled — they don't inherit from each
other, and third parties can drop in their own adapter without a
sub-classing dance. `isinstance(p, LLMProvider)` still works for
defensive checks.

**Why shared dataclasses (`Message`, `ToolCall`, `ChatResponse`, etc.).**
Each SDK's message shape is subtly different. The adapters normalize on
the way in and out so agents always see the same types. This is the
single most important design choice for keeping `agents/*.py` files
short, readable, and provider-agnostic.

**Why `ModelTier` (`"fast" | "standard" | "reasoning"`).** Agent code
should say "I want a fast model for this tool-using step" rather than
hard-coding `gpt-5-mini`. The tier resolves to a concrete model per
provider, which means (a) swapping providers is one line in the
orchestrator and (b) cost discipline is explicit and greppable.

**Why a `with_thinking(budget)` method that returns a new provider.**
Extended thinking is a per-call setting on every provider, but agents
don't want to thread `thinking_budget` through every `chat` call. A
configured-once "thinking-enabled" copy of the provider is ergonomic and
keeps the tier/budget decision at agent-construction time.

---

## 4. Agent layer — one base class, seven specialists

`src/alpha_agents/agents/base.py` is a deliberately minimal ~60-line
scaffold, not a framework:

- `Agent` (ABC) — each subclass implements `run(state: RunState) -> None`.
  Helpers: `_structured(messages, schema)` asks the model for a JSON
  object and validates against a Pydantic schema with a one-retry loop;
  `_extract_json(text)` handles both bare `{...}` responses and fenced
  ```json blocks.
- `ToolLoop` — generic tool-use loop. Repeatedly calls
  `chat_with_tools`, dispatches requested tool calls against the tool
  registry, stitches results back into the transcript, stops when the
  model no longer requests tools or when `max_steps` is hit.

Seven specialists, each in its own file under `src/alpha_agents/agents/`:

| Agent | Model tier | Pattern | Why |
|---|---|---|---|
| `macro` | fast | `ToolLoop` | Pulls FRED snapshot; no reasoning needed. |
| `news` | fast | `ToolLoop` | RSS aggregator + keyword filter; no reasoning needed. |
| `regime` | reasoning + thinking | `_structured` → `MacroBrief` | Classification benefits from slow deliberate reasoning over macro + news. |
| `hypothesis` | reasoning + thinking | `_structured` → `list[Hypothesis]` | Generating 2–3 testable strategies is creative + analytical; extended thinking pays off. |
| `backtest` | none (deterministic) | direct Python call | Pure code execution; no LLM needed. |
| `critic` | standard | `_structured` → `CriticReview` | Overfitting / regime-fit review is mechanical; standard tier is enough. |
| `writer` | standard | `_structured` → `InvestmentMemo` | Long-form synthesis, but no novel reasoning. |

**Why split data-fetching (`ToolLoop`) from synthesis (`_structured`).**
Data fetchers benefit from the model orchestrating tool calls; the model
needs freedom to iterate. Synthesis steps benefit from a strict JSON
contract — no tools, one call, schema-validated output. Mixing the two
patterns in one agent produces muddy prompts and unreliable output.

**Why limit "thinking" to `regime` + `hypothesis` only.** Opus-tier /
o-series / Gemini-Thinking calls are expensive. Restricting them to the
two agents where deliberation demonstrably changes the output keeps the
full-pipeline cost in the low cents rather than low dollars per run.

**Why the `backtest` agent has no LLM.** The hypothesis agent produces a
fully-specified `Hypothesis` Pydantic object. Running each through the
backtest tool is deterministic Python — giving an LLM the wheel here
adds cost, latency, and failure modes for zero gain.

---

## 5. Orchestrator — DAG, not free-form chat

`src/alpha_agents/orchestrator/graph.py` is a tiny DAG runner:

- `Node` = `(name, agent, depends_on)` dataclass.
- `build_default_pipeline(provider, thinking_budget)` constructs the
  seven-node DAG: `macro` and `news` run in parallel; `regime` waits
  for both; `hypothesis` waits for `regime`; `backtest → critic → writer`
  is a linear tail.
- `run_pipeline(nodes, state, on_event, max_parallel=4)` walks the graph
  with a `ThreadPoolExecutor`, runs ready nodes in parallel, calls
  `on_event(state, node_name)` after each node completes — useful for
  Streamlit live traces.

**Why a DAG, not free-form multi-agent chat.** Free-form "agents talking
to each other" looks great in a demo and is hostile to debug. A DAG is:

- **Predictable** — same graph every run.
- **Observable** — every agent's inputs and outputs are visible on
  `RunState`.
- **Evaluable** — trajectory scoring (§9) only works on a pipeline with
  a known expected sequence of tool calls.
- **Parallel where it should be** — `macro` and `news` have no
  dependency, so they run in threads.
- **~100 lines** — no external dependency on LangGraph, AutoGen, or
  CrewAI.

Notebook 04 includes an appendix on when free-form orchestration would
actually be preferable (open-ended research, no clear DAG, interactive
delegation). For a production-leaning "analyze → propose → test →
review → write" workflow, the DAG is the right call.

**Why `ThreadPoolExecutor`, not asyncio.** The LLM SDKs have mature
synchronous clients; their async clients are less consistent across
providers. Agents are I/O-bound on HTTP, so threads give the same
speed-up with half the cognitive load. This is a deliberate pragmatism
choice — `asyncio` would buy us nothing measurable at this scale.

---

## 6. Shared state — Pydantic `RunState`

`src/alpha_agents/schemas/run_state.py` carries the entire pipeline's
working memory:

- `question`, `universe`, `provider` — user-supplied inputs.
- `macro_brief`, `news_digest`, `hypotheses`, `backtests`, `critic_review`,
  `memo` — populated in order as agents complete.
- `events: list[AgentEvent]` — append-only log of every agent start/end
  and every tool call/result, with payloads. This is the trajectory
  eval's input.
- `status`, `started_at`, `ended_at` — lifecycle metadata.
- `record(agent, kind, **payload)` — the one write path for events.

**Why one shared Pydantic state instead of message-passing.** Agents
need to read each other's outputs (`regime` reads `macro_brief` +
`news_digest`; `writer` reads everything). A message bus would be
overkill; a shared state object is the obvious shape for a DAG pipeline.
Pydantic validation catches contract drift between agents at runtime.

**Why an event log and not just final outputs.** The trajectory eval
(§9) scores whether the right tools were called in the right order.
Without an event log, trajectory scoring is impossible — and trajectory
scoring is the single most under-demonstrated skill in portfolio
projects.

---

## 7. Tools — live once, surface twice

`src/alpha_agents/tools/*.py` are plain Python functions:

- `market_data.py` — yfinance: `get_quote`, `get_price_history`,
  `list_tickers_in_universe`.
- `macro_data.py` — FRED via `fredapi`: `macro_snapshot` (11-series
  bundle), `get_macro_series`.
- `news.py` — feedparser RSS: `fetch_news`.
- `sec.py` — SEC EDGAR via `httpx`: `get_recent_filings`.
- `backtest.py` — pandas-based vectorized backtester:
  `backtest_strategy` over four strategy kinds (momentum, trend-ma,
  mean-reversion, buy-hold).

Each is wrapped **once** in `tools/registry.py` as a `Tool`
(name + description + JSON Schema parameters + callable). The registry
is consumed in two places:

1. **Provider-native function calling** — `Tool.to_definition()` emits a
   `ToolDefinition`, which each adapter converts to its provider's
   function-call shape.
2. **MCP servers** — `src/alpha_agents/mcp_servers/*_server.py` import
   the same `Tool`s and publish them over stdio MCP.

**Why wrap once.** Duplicating the tool schema in provider adapters AND
in MCP servers would guarantee drift the first time an argument is
added. One registry = one change.

**Why a JSON Schema `parameters` dict, not a Pydantic model.** Each
provider's function-call API already takes JSON Schema. Pydantic →
JSON Schema is a lossless round-trip but needlessly ceremonious for
tool definitions that don't flow into agent code.

**Why a disk cache (`tools/_cache.py`).** Every tool call is cached to
`data/cache/<namespace>/<hash>.json`. Notebooks re-run for free;
Streamlit demos work without API keys when cache hits; eval runs are
reproducible. The cache is opt-out per call via `_cache=False`.

---

## 8. MCP servers — interop, not just local tools

`src/alpha_agents/mcp_servers/{market_data,macro,news}_server.py` each:

1. Import the same `Tool` objects from the registry.
2. Register them with an MCP `Server` via `list_tools` / `call_tool`.
3. Run over stdio when invoked as a script.

Notebook 03 walks through connecting each provider's SDK to one of these
servers.

**Why include MCP servers at all.** MCP is the industry-standard tool
protocol as of 2026. Not showing it would be a visible gap on an AI
Engineering portfolio. More importantly, it lets the project prove one
real claim: **the same three tool servers work across all three
providers**, which is the interoperability promise MCP was designed to
deliver.

**Why stdio transport, not HTTP.** Stdio MCP is the simplest transport
that actually works with all three SDKs; no port management, no auth
plumbing, and it's what Claude Code and most MCP-aware tools use in
practice. HTTP MCP is a natural next step if the servers need to run
remotely.

**Why three servers, not one.** Each server groups naturally related
tools (market, macro, news). Smaller servers have cleaner capability
lists and compose more flexibly when a future agent only needs one of
them.

---

## 9. Evaluation stack — the differentiator

`src/alpha_agents/evals/` is where this portfolio project earns its
keep. Four independent pieces:

### 9.1 Golden scenarios — `evals/golden/`

Three labeled JSON scenarios: `covid_2020`, `soft_landing_2024`,
`stagflation_1974`. Each declares `question`, `universe`, `as_of`, and
an `expected` block: acceptable `regime_options`, required
`expected_tools`, recommendation `bias` (`bullish` / `bearish` /
`defensive` / `neutral`), `max_trajectory_steps`.

**Why labeled scenarios instead of random pulls.** Trajectory + judge
scoring needs ground truth. A golden set also anchors the benchmark
harness: we compare providers on **the same** scenarios, every time.

### 9.2 Trajectory scoring — `evals/trajectory.py`

Deterministic (no LLM). Given a `RunState` + `Scenario`:

- `tool_coverage = 1 - |expected_tools \ called_tools| / |expected_tools|`
- `step_budget_hit = len(events) <= max_trajectory_steps`
- `regime_match = macro_brief.regime in regime_options`
- `recommendation_match = memo.recommendation in accepted_recs(bias)`
- `total = mean(all four components in [0,1])`

**Why deterministic trajectory first.** Judge scores are noisy and
expensive. A trajectory eval tells you in milliseconds whether the
pipeline *did the right things* — call the right tools, produce a
regime in the expected set, end with a recommendation consistent with
the scenario's bias. It catches structural regressions (missing tool,
wrong regime) without an API call.

### 9.3 LLM-as-judge — `evals/judge.py`

A neutral judge provider scores the final memo 1–5 on five rubric
dimensions: `groundedness`, `regime_fit`, `specificity`, `rigor`,
`clarity`, plus an `overall` and one-sentence `comment`. Returned as a
`JudgeScore` Pydantic model.

**Why a judge.** Trajectory scoring tells you the pipeline executed
correctly; the judge tells you whether the *output* is any good —
whether the memo is grounded, specific, and rigorous. The two together
cover structure and quality.

**Why a cross-provider judge.** When benchmarking OpenAI vs Anthropic
vs Google, judging an OpenAI memo with an OpenAI model is a
single-vendor echo chamber. `run_bench` accepts a `judge_provider`
parameter that should be **different** from the providers being
benchmarked.

**Why 1–5 per dimension, not a single score.** Rubrics make judges
more discriminating (five anchored scales instead of one fuzzy one) and
surface *where* a memo fails, not just that it failed.

### 9.4 Cost / latency aggregation — `evals/metrics.py`

`aggregate_usage(state, provider, model_hint)` rolls up
`input_tokens`, `output_tokens`, `thinking_tokens`,
`cached_input_tokens`, USD cost (via `provider.estimate_cost_usd`), and
wall time.

**Why per-run usage as a first-class metric.** "Which provider is
best?" is meaningless without cost and latency on the same axis as
quality. The bench harness (§10) reports all three together.

### 9.5 Head-to-head bench — `evals/bench.py`

`run_bench(providers, scenarios, judge_provider, thinking_budget)`:

- Cross-product of providers × scenarios → builds a fresh pipeline per
  cell, runs it, collects `TrajectoryScore` + `JudgeScore` + usage.
- `BenchReport.to_records()` returns a list of dicts ready for a
  pandas DataFrame or a Streamlit table.

**Why dicts instead of a Pydantic result model.** DataFrames want flat
dicts, and the bench output is *displayed*, not *consumed*. Flat dicts
keep the notebook + Streamlit rendering trivial.

---

## 10. Cost discipline — three levers

Running the full seven-agent pipeline once on one provider costs a few
cents; running it three times (bench) costs tens of cents per scenario.
With three scenarios and three providers plus a judge, a full bench run
is around $1–$3. That stays acceptable because of three deliberate
choices:

1. **Model tiers.** `macro`, `news` use `"fast"` (Haiku / gpt-5-mini /
   Gemini Flash). `critic`, `writer` use `"standard"` (Sonnet / gpt-5 /
   Gemini Pro). Only `regime` + `hypothesis` use `"reasoning"` + extended
   thinking. The three steps that would dominate the bill are exactly
   the three that need the intelligence.
2. **Disk cache on all tools.** Rerunning a notebook hits `data/cache/`
   instead of yfinance / FRED / RSS. Rate-limit-friendly and
   deterministic.
3. **Cached golden scenarios.** The `data/samples/` directory ships
   cached tool responses for the three golden scenarios so the
   end-to-end demo runs offline.

---

## 11. UI framework — Streamlit

**Chosen:** Streamlit, three-page app under `src/alpha_agents/app/`.

**Alternatives considered:**

| Option | Why not |
|---|---|
| **Gradio** | Good for model demos, poor for multi-page dashboards with tables and live traces. |
| **Dash / Plotly** | Flexible but callback-heavy. Too much plumbing for a small demo. |
| **FastAPI + React** | The "real" answer for a product. For a portfolio piece it's multi-month overbuild. |
| **Notebooks only** | No shareable UI. The notebooks exist; the Streamlit app is the thing a recruiter can click. |

**Why Streamlit wins:** pure Python, free hosting via Community Cloud
(same as Portfolio-Simulator and IIP), `@st.cache_resource` fits the
provider-client pattern exactly, and multi-page apps need zero plumbing
— each file in `app/pages/` is a page.

**Three pages:**

- **Home.py** — landing page with provider status + quick links.
- **pages/1_Run_Pipeline.py** — pick provider + question + universe;
  live-stream agent events, show each agent's output, render the final
  memo.
- **pages/2_Provider_Bench.py** — pre-computed benchmark dataframe:
  trajectory + judge scores + cost + latency per (provider, scenario).
- **pages/3_Eval_Explorer.py** — browse golden scenarios + individual
  trajectory + judge scores.

**Trade-offs accepted:** Streamlit reruns the whole script on every
widget change. The pipeline is expensive enough that live interactive
runs must guard against duplicate triggers; provider clients are cached
with `@st.cache_resource`. Cloud cold-start is ~30s — fine for a demo.

---

## 12. Hosting — Streamlit Community Cloud

**Chosen:** Streamlit Community Cloud (free tier), same as
Portfolio-Simulator and IIP.

**Why.** Free, GitHub-integrated, HTTPS by default, TOML-based secrets
manager, no Docker. Deployment is a three-click affair after the repo
is pushed.

**Deployment shim.** Streamlit Cloud runs
`streamlit run src/alpha_agents/app/Home.py`. `pip install -e .` happens
automatically because `pyproject.toml` is at the root; `src/alpha_agents/`
is importable because editable-install adds `src/` to `sys.path`.

**What the Cloud app does.** Loads a provider client (or multiple),
runs the full pipeline on demand, and renders results. No persistence —
the app is read-only against the LLMs + cached tool data. All artifacts
that matter (golden scenarios, cached API responses, bench results) are
shipped in the repo.

**What it does NOT do.** No training. No database. No user accounts.
If a later iteration wants to capture user feedback (thumbs-up/down on
memos), Supabase with RLS — the pattern from IIP — is the first thing
to reach for.

---

## 13. Pedagogical arc — eight notebooks

Each notebook stands alone but builds on the previous. Every notebook
shows **the same concept on all three providers** to reinforce the
abstraction.

1. **`01_provider_abstraction.ipynb`** — Protocol pattern; call
   OpenAI/Anthropic/Gemini with identical code.
2. **`02_tool_use_fundamentals.ipynb`** — Native function calling,
   structured outputs, per-provider gotchas.
3. **`03_mcp_servers.ipynb`** — Build a market-data MCP server; connect
   from each provider's SDK.
4. **`04_multi_agent_orchestration.ipynb`** — Orchestrator + specialists;
   show the DAG; observe hand-offs. Appendix: when free-form agents are
   preferable.
5. **`05_extended_thinking.ipynb`** — Reasoning budgets; quality deltas;
   when it's worth the cost.
6. **`06_agent_evaluations.ipynb`** — Trajectory eval, LLM-as-judge,
   golden sets; score a real agent run.
7. **`07_provider_benchmark.ipynb`** — Run full pipeline on all 3;
   comparison table + insights.
8. **`08_end_to_end_case_study.ipynb`** — Replay a known macro regime
   (COVID 2020 shock) using cached data; system produces a memo without
   API keys.

**Why eight and not four.** Four would be tight on a single topic each;
eight gives one notebook per concept at breathing-room depth, which is
the right density for a reader who wants to learn *from* the code, not
just see a demo.

**Why cached case-study data in notebook 08.** A notebook that needs
three paid API keys to execute is one a reader won't execute. The case
study replays cached macro + news + price data so the full pipeline
runs offline.

---

## 14. Secrets and configuration

| File | Purpose | Gitignored? |
|---|---|---|
| `.env` | Local env vars (provider + FRED keys) | yes |
| `.streamlit/secrets.toml` | Local mirror of Streamlit Cloud secrets | yes |
| `.streamlit/config.toml` | Dark theme + app-wide config | no — committed |
| `data/cache/` | Tool-response cache (reproducible, replayable) | yes |
| `data/samples/` | Shipped cached data for offline demos | no — committed |
| `.claude/` | Claude Code session state | yes |

`src/alpha_agents/settings.py` is a `pydantic-settings` class that reads
from `.env` and the environment. Keys are all `Optional` —
`settings.available_providers()` returns the list of providers whose key
is actually set, and the app/Streamlit pages reflect this live.

**Required secrets (all optional until you want that feature):**

- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` — at least
  one for live calls; offline demos need none.
- `FRED_API_KEY` — free, needed only for *fresh* macro pulls; cached
  data ships without it.
- `SEC_USER_AGENT` — EDGAR requires a user-agent string; has a sensible
  default.

---

## 15. Testing — pytest

`tests/` is split by concern:

- `tests/test_schemas.py` — Pydantic models validate / reject as
  expected.
- `tests/test_tools.py` — tool signatures + cache behavior.
- `tests/test_backtest.py` — vectorized backtester against synthetic
  prices (mocked yfinance), covering all four strategy kinds.
- `tests/test_agents_json.py` — `_extract_json` handles bare braces and
  fenced ```json blocks; `_structured` raises cleanly on validation
  errors.
- `tests/test_evals.py` — trajectory scoring on constructed `RunState`s
  with known expected outputs.

**What we deliberately don't test end-to-end with real LLM calls.** Any
test that calls a real provider is flaky, slow, and costs money. The
evaluation stack (§9) is the production harness for that — it runs
against a golden set and reports quality; `pytest` is for the code
around the LLM calls. Mocking providers in pytest is easy because
`LLMProvider` is a Protocol: a fake implementation is ~15 lines.

---

## 16. What I deliberately left for later

- **Long-term memory.** `src/alpha_agents/memory/` is scaffolded for a
  SQLite-backed run history (inspired by Portfolio-Simulator) but not
  yet wired into the orchestrator. Adding per-run persistence is a
  natural next step once the demo logs a meaningful number of runs.
- **Free-form multi-agent orchestration.** Notebook 04 includes an
  appendix on when this is preferable; actually building it (e.g.
  LangGraph or Claude Agent SDK subagents) is a follow-up project, not
  an addition to this one.
- **Per-agent W&B / MLflow tracing.** `RunState.events` is the
  in-repo trace. Exporting to an external tracker would be useful for
  long benchmark sweeps but is a distraction from the core demo.
- **Real-time streaming in the Streamlit trace.** `run_pipeline` calls
  `on_event(state, node_name)` after each node completes. Extending
  this to *within-node* streaming (token-level trace of the `regime`
  agent's thinking) is a nice-to-have but needs provider-specific
  streaming glue in each adapter.
- **Cost-aware scheduling.** The bench currently runs every scenario on
  every provider. A budget cap that skips expensive combos when the
  budget is near zero would be useful for CI sweeps.
- **More golden scenarios.** Three is enough to prove the harness
  works; ten would make the bench statistically meaningful. Adding them
  is straightforward — copy `covid_2020.json`, relabel.
- **Evaluator calibration.** Judge scores drift between model versions;
  periodic re-calibration against a human-labeled subset would tighten
  the benchmark over time.

---

## 17. Summary — the one-paragraph version

Alpha-Agents is a **macro-aware quant strategy co-pilot** written in
**Python 3.11+** as a **seven-agent DAG** that produces an investment
memo from a ticker universe + research question. Every agent depends
only on an `LLMProvider` **Protocol**, implemented by adapters for
**OpenAI**, **Anthropic**, and **Google**. Two agents (`regime`,
`hypothesis`) use **extended thinking**; the rest use fast or standard
model tiers for cost discipline. Tools live as plain Python functions
that are wrapped once and surfaced twice — as **provider-native
function calls** and as **MCP servers** — and every tool response is
disk-cached so notebooks and the Streamlit demo run offline. An
**evaluation stack** (trajectory scoring + LLM-as-judge + golden set +
cross-provider head-to-head bench) measures every iteration. The
deliverable is eight pedagogical notebooks, a three-page Streamlit app
deployed to **Streamlit Community Cloud**, and a pytest suite — all
free to run, and designed to demonstrate the four SOTA agentic-AI
techniques (MCP, multi-agent orchestration, extended thinking,
evaluations) in one coherent codebase.
