"""Final investment memo — the writer agent's output."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class MemoSection(BaseModel):
    heading: str
    body: str


class InvestmentMemo(BaseModel):
    """End-of-pipeline deliverable. Grounded in macro brief + backtests."""

    title: str
    as_of: date
    regime: str
    thesis: str = Field(description="One-paragraph investment thesis.")
    recommendation: Literal["buy", "overweight", "neutral", "underweight", "avoid"]
    conviction: float = Field(ge=0.0, le=1.0)
    sections: list[MemoSection]
    key_risks: list[str]
    watch_list: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
