# Deployment Guide — Streamlit Cloud + LLM Providers

This guide walks through deploying Alpha-Agents as a 24/7 hosted Streamlit
app where a visitor can run the full seven-agent pipeline, compare
providers head-to-head, and browse golden-scenario evaluations.

**Stack:**
- **Hosting:** Streamlit Community Cloud (free)
- **LLMs:** OpenAI + Anthropic + Google (pay-as-you-go; offline demos
  work with zero keys)
- **Data sources:** FRED (free API), yfinance (no key), public RSS, SEC
  EDGAR (no key — just a user-agent string)
- **Auth:** none — the app is read-only against LLMs and cached tool
  data; no user data is stored.
- **Persistence:** none on the cloud. Cached tool responses ship in the
  repo under `data/samples/` for offline demo.

---

## Prerequisites

- A GitHub account with this repo pushed to it.
- API keys for **at least one** LLM provider you want to demonstrate.
  All three (OpenAI, Anthropic, Google) is the full experience; one is
  enough to boot.
- A FRED API key (free — https://fred.stlouisfed.org/docs/api/api_key.html)
  if you want to refresh macro snapshots beyond the shipped cache.
- Python 3.11+ locally.

Install the package locally with the dev extras (needed for tests +
notebooks):

```bash
pip install -e ".[dev]"
```

---

## Step 1: Commit and push the code to GitHub

Make sure all changes are committed and pushed:

```bash
cd "C:/Users/mathi/Documents/Github repos/Alpha-Agents"
git add -A
git commit -m "your commit message"
git push origin main
```

Streamlit Cloud deploys from a branch on GitHub; it needs the repo to be
accessible (public is fine; private works too if the cloud account has
access).

---

## Step 2: Get your LLM provider API keys

You need at least one. More is better because the **Provider Bench** page
only shows results for providers that are actually configured.

### OpenAI

1. https://platform.openai.com/api-keys → **Create new secret key**.
2. Copy the key starting with `sk-...`. You can't see it again.
3. Optional: set a monthly usage limit in the Usage settings. A full
   bench run is a few tens of cents; a defensive cap of $5/month is
   plenty.

### Anthropic

1. https://console.anthropic.com/settings/keys → **Create Key**.
2. Copy the key starting with `sk-ant-...`.
3. Set a workspace spending limit in Settings → Billing → Usage Limits.

### Google (Gemini)

1. https://aistudio.google.com/apikey → **Get API key** → **Create API
   key in new project**.
2. Copy the key starting with `AIza...`.
3. Gemini's free tier is generous; a paid tier is needed for the
   `gemini-3-pro` reasoning model the project's `"reasoning"` tier maps
   to.

---

## Step 3: Get a FRED API key (optional but recommended)

The macro agent pulls an 11-series FRED bundle. A cached response ships
in `data/samples/` so the Streamlit demo's default scenarios work
without a key. If you want to refresh macro data live:

1. https://fred.stlouisfed.org/docs/api/api_key.html → **Request API
   Key**.
2. Free, instant, no credit card.
3. Copy the 32-character key.

Without a FRED key, the app falls back to the cached snapshot and a
warning is logged. That's fine for a demo.

---

## Step 4: Try it locally first

Before deploying, make sure the app boots on your machine:

```bash
# 1. Put your keys in .env
cp .env.example .env
# edit .env and set at least ONE of:
#   OPENAI_API_KEY=sk-...
#   ANTHROPIC_API_KEY=sk-ant-...
#   GOOGLE_API_KEY=AIza...
# and optionally:
#   FRED_API_KEY=...

# 2. Run the tests
pytest -q

# 3. Launch the app
streamlit run src/alpha_agents/app/Home.py
```

The Home page should show a green dot next to each provider whose key is
set. Click **Run Pipeline**, pick the configured provider, and run a
small scenario. A full run takes 20–40 seconds on the `"fast"` tier and
1–2 minutes with extended thinking on.

If everything works locally, you're ready to deploy.

---

## Step 5: Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **New app**.
3. Fill in:
   - **Repository**: `your-username/Alpha-Agents`
   - **Branch**: `main`
   - **Main file path**: `src/alpha_agents/app/Home.py`
4. Click **Advanced settings**.
5. Set **Python version** to `3.11`.
6. In the **Secrets** text box, paste (replacing placeholders with real
   values from Step 2). Only include the providers you want to enable:

```toml
OPENAI_API_KEY    = "sk-..."
ANTHROPIC_API_KEY = "sk-ant-..."
GOOGLE_API_KEY    = "AIza..."

# Optional: refresh macro data live instead of using the shipped cache.
FRED_API_KEY = "..."

# Optional: set which provider is preselected in the UI.
ALPHA_AGENTS_DEFAULT_PROVIDER = "anthropic"

# Optional: override SEC EDGAR user-agent (a string is required by SEC).
SEC_USER_AGENT = "Alpha-Agents research; your-name@example.com"
```

> **Important:** these are the **only** secrets the app needs. Do NOT
> put a database URL, auth provider key, or anything that implies
> persistence — the app doesn't have any.

7. Click **Deploy!**

---

## Step 6: Verify the app works end-to-end

1. Wait 2–3 minutes for the build. Watch the logs in the Cloud dashboard
   — the build installs ~40 Python packages (heaviest are `yfinance`,
   `plotly`, `streamlit`).
2. Once deployed, you'll get a URL like
   `https://alpha-agents-<hash>.streamlit.app`.
3. Open it — the **Home** page should list configured providers with a
   🟢 dot next to each one whose secret is set.
4. Click **Run Pipeline** in the sidebar. Pick a provider, keep the
   default scenario, and click **Run**.
5. You should see the agent trace populate live (`macro` and `news`
   first, in parallel; then `regime`, then `hypothesis`, then
   `backtest`, `critic`, `writer`). Each event is timestamped.
6. Wait for the pipeline to finish and confirm the final investment
   memo is rendered at the bottom.
7. Click **Provider Bench** — if you configured more than one provider,
   you can run a small cross-provider comparison on the shipped golden
   scenarios.
8. Click **Eval Explorer** — browse the three golden scenarios
   (`covid_2020`, `soft_landing_2024`, `stagflation_1974`) and the
   expected trajectory shape for each.

If any of these fail, the Streamlit Cloud **Manage app → Logs** pane is
the first place to look.

---

## Step 7: (Optional) Pre-compute a bench dataset and commit it

The **Provider Bench** page runs a live cross-product by default, which
burns real provider tokens each time a visitor opens it. For a
portfolio-piece demo, pre-compute the bench once and commit the result:

```bash
# Run the bench locally with live keys.
python -c "
from alpha_agents.evals.bench import run_bench
from alpha_agents.evals.golden.loader import load_all
import json, pathlib
rep = run_bench(['openai', 'anthropic', 'google'],
                scenarios=load_all(),
                judge_provider='anthropic')
pathlib.Path('data/bench_latest.json').write_text(
    json.dumps(rep.to_records(), indent=2, default=str))
"

git add data/bench_latest.json
git commit -m "refresh provider bench results"
git push
```

The **Provider Bench** Streamlit page prefers `data/bench_latest.json`
if present and only falls back to live runs when the user opts in. This
turns the demo into a zero-cost experience for visitors while still
being *honestly* representative of the pipeline's behavior.

Refresh the file periodically — pricing changes, new model versions
ship, and stale bench numbers are worse than none.

---

## Step 8: Monitoring and quotas

### Provider usage

Every provider dashboard has a usage page:

- OpenAI: https://platform.openai.com/usage
- Anthropic: https://console.anthropic.com/settings/billing
- Google: https://aistudio.google.com/app/billing

Set monthly spending limits. A full bench run is ~$1–$3; unattended
traffic shouldn't meaningfully move that number, but a bot scraping the
Streamlit URL will.

### Streamlit Cloud analytics

The **Manage app** dashboard shows a rough viewers count. Zero setup,
no drill-down — good enough for "did anyone look at this in the last
week".

### App-side cost guards

`src/alpha_agents/evals/metrics.py` reports `estimated_cost_usd` per
run. The Run Pipeline page surfaces this at the top of the memo card.
If costs creep up, the two effective knobs are:

1. Drop the `thinking_budget` in the Run Pipeline form (default 8000 →
   4000 halves the reasoning tokens).
2. Switch provider default to Gemini Flash — consistently the cheapest
   option at this project's scale.

---

## Step 9: Updating the deployment

Any push to the tracked branch on GitHub triggers a rebuild on Streamlit
Cloud (~2 minutes). Shipping a new agent, a new golden scenario, or a
provider upgrade is just:

```bash
git commit -am "..."
git push
```

To force a rebuild without a commit (e.g. after rotating a secret):
Streamlit Cloud dashboard → your app → **Manage app** → **Reboot app**.

---

## Step 10: Local development (unchanged)

None of the above affects local development. With no `.env` set:

- The app boots with zero providers enabled. Run Pipeline will show a
  "no provider configured" warning. Provider Bench falls back to the
  committed `data/bench_latest.json` if present; Eval Explorer works
  fully offline against the golden set.
- Notebooks 01–07 need at least one provider key to execute. Notebook
  08 runs offline against cached data only.
- `pytest -q` runs green without any keys — every test uses fake
  providers or mocked HTTP.

```bash
# Fresh clone flow
git clone https://github.com/your-username/Alpha-Agents.git
cd Alpha-Agents
pip install -e ".[dev]"
cp .env.example .env  # fill in keys if you have them
pytest -q             # should pass in < 30s
streamlit run src/alpha_agents/app/Home.py
```

To test the cloud-secrets path locally, create `.streamlit/secrets.toml`
(gitignored) with the same format as the Streamlit Cloud secrets box.
Streamlit prefers `secrets.toml` over `.env` when both are present — a
handy way to rehearse the deployed configuration.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| App boots but all providers show ⚪ | The corresponding `*_API_KEY` secrets aren't set on Streamlit Cloud. Check Advanced settings → Secrets. |
| `openai.AuthenticationError: Incorrect API key` | The `OPENAI_API_KEY` value is wrong, revoked, or has a leading/trailing space. Rotate and re-paste. |
| `anthropic.BadRequestError: thinking is not supported` | The model defaulted to `claude-haiku`, which doesn't accept `thinking`. Check you're on the `reasoning` tier (Opus). |
| `google.api_core.exceptions.InvalidArgument: 400 thinking_config` | Gemini 2.5+ supports `thinking_config`; older models don't. Confirm the `reasoning` tier resolves to `gemini-3-pro` or `gemini-2.5-pro`. |
| `yfinance` returns empty frame | yfinance is unofficial and occasionally rate-limits. Cached data under `data/cache/` should hit on reruns; delete the stale cache file to force a refetch. |
| `FileNotFoundError: data/samples/...` | The `data/samples/` directory wasn't packaged. Re-run `git pull` and verify the cached scenarios are committed (they should be — only `data/cache/` is gitignored). |
| Cold-start takes 30+ seconds | Streamlit Cloud free tier sleeps after ~15 minutes of inactivity. Expected and harmless. |
| Build fails on `google-genai` install | Check Python version is 3.11 in Advanced settings. `google-genai` requires 3.9+ and works on 3.11 in practice. |
| `ModuleNotFoundError: alpha_agents` | Streamlit Cloud didn't install the package in editable mode. Confirm `pyproject.toml` is at the repo root (not under `src/`). |
| SEC EDGAR returns 403 | EDGAR requires a non-empty User-Agent. Set `SEC_USER_AGENT` in secrets to something like `"Alpha-Agents research; your-name@example.com"`. |

---

## Architecture notes

- **Stateless by design.** The app has no database, no auth, no
  persistence. Every page is either a live pipeline run, a pre-computed
  result from the repo, or a golden-scenario browser. Moving to a
  stateful app would require adding Supabase (the IIP pattern); doing
  so without a clear reason would just add a point of failure.
- **Tool cache is ephemeral on Cloud.** `data/cache/` is not persistent
  across Cloud redeploys. Shipped cached scenarios live in
  `data/samples/` and **are** persistent because they're in git.
- **Bench on cloud vs local.** Running the full bench via the UI on
  every visit is expensive; the recommended pattern is "compute once
  locally, commit the JSON, show it on Cloud."
- **Cold start cost.** The first request after sleep reloads all
  provider clients (`@st.cache_resource`) and rehydrates tool caches.
  Typical cold start is 30s; warm requests complete in under a second
  until a pipeline run is triggered.
- **Secret rotation.** Rotate provider keys any time — paste the new
  value into Streamlit Cloud secrets and reboot the app. Keys never
  touch the repo; `.env` and `.streamlit/secrets.toml` are both
  gitignored.
