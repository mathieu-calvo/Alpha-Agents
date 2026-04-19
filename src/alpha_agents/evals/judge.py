"""LLM-as-judge for memo quality.

A neutral judge model scores the final memo on five rubric dimensions. To
avoid single-provider bias, callers typically pass a judge from a *different*
provider than the one that produced the memo.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from alpha_agents.agents.base import _extract_json
from alpha_agents.providers.base import LLMProvider, Message
from alpha_agents.schemas.memo import InvestmentMemo

_RUBRIC = """
Rate this investment memo on each dimension from 1 (poor) to 5 (excellent):
- groundedness: claims are traceable to the supplied macro/news/backtest context
- regime_fit: recommendation is consistent with the classified regime
- specificity: strategy idea is concrete and executable, not generic
- rigor: acknowledges overfitting and data-window limitations
- clarity: tight, well-structured prose suitable for an investment committee
Also give a one-sentence `comment` and a total `overall` in [1,5].
Reply ONLY with JSON matching the schema.
"""


class JudgeScore(BaseModel):
    groundedness: float = Field(ge=1, le=5)
    regime_fit: float = Field(ge=1, le=5)
    specificity: float = Field(ge=1, le=5)
    rigor: float = Field(ge=1, le=5)
    clarity: float = Field(ge=1, le=5)
    overall: float = Field(ge=1, le=5)
    comment: str


def judge_memo(
    memo: InvestmentMemo,
    context: str,
    *,
    judge: LLMProvider,
) -> JudgeScore:
    """Run the rubric over a memo using the given judge provider."""
    schema = JudgeScore.model_json_schema()
    response = judge.chat(
        [
            Message(role="system", content=(
                "You are a senior risk officer reviewing an AI-produced investment memo. "
                "Be strict. Reply ONLY with JSON validating against the provided schema."
            )),
            Message(role="user", content=(
                f"Schema:\n{schema}\n\n"
                f"Context (what the memo was based on):\n{context}\n\n"
                f"Memo:\n{memo.model_dump_json(indent=2)}\n\n"
                f"{_RUBRIC}"
            )),
        ],
        model=judge.default_model("standard"),  # type: ignore[arg-type]
        temperature=0.0,
        max_tokens=1000,
    )
    return JudgeScore.model_validate(_extract_json(response.text))
