"""News intelligence specialist.

Uses the `fetch_news` tool (and optionally `get_recent_filings` when the
question names specific tickers), then emits a `NewsDigest` summarising what
matters for the current macro context.
"""

from __future__ import annotations

from datetime import datetime

from alpha_agents.agents.base import Agent, ToolLoop
from alpha_agents.providers.base import Message
from alpha_agents.schemas.news import NewsDigest
from alpha_agents.schemas.run_state import RunState
from alpha_agents.tools.registry import get_tool


class NewsAgent(Agent):
    """Aggregates recent market-relevant news into a structured digest."""

    name = "news"

    SYSTEM_PROMPT = (
        "You are a markets news analyst. Fetch recent headlines using the "
        "`fetch_news` tool and — when tickers are mentioned — `get_recent_filings`. "
        "Produce a concise digest: 10–15 signal-relevant items, the 3–5 dominant "
        "themes, and any signals that could shift the macro regime."
    )

    def run(self, state: RunState) -> None:
        state.record(self.name, "start")

        loop = ToolLoop(
            self.provider,
            tools=[get_tool("fetch_news"), get_tool("get_recent_filings")],
            max_steps=4,
            model_tier="fast",
        )
        question = (
            f"Research question: {state.question}\n"
            f"Universe of interest: {', '.join(state.universe) or 'broad market'}\n\n"
            "Fetch recent news, then stop and let the downstream agent synthesize."
        )
        loop.run(
            [Message(role="system", content=self.SYSTEM_PROMPT),
             Message(role="user", content=question)],
            state,
            self.name,
        )

        # Now synthesize the digest as structured output.
        digest_prompt = (
            f"Based on the news you just gathered (visible in the conversation), "
            f"produce a `NewsDigest`. Research question: {state.question}. "
            f"Universe: {', '.join(state.universe) or 'broad market'}. "
            f"As-of timestamp: {datetime.utcnow().isoformat()}Z."
        )
        digest = self._structured(
            [
                Message(role="system", content=self.SYSTEM_PROMPT),
                Message(role="user", content=digest_prompt),
            ],
            NewsDigest,
            max_tokens=3000,
        )
        state.news_digest = digest
        state.record(self.name, "artifact", artifact="news_digest", items=len(digest.items))
        state.record(self.name, "end")
