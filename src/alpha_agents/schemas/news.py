"""News / filings intelligence schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl

NewsSentiment = Literal["bullish", "bearish", "neutral", "mixed"]


class NewsItem(BaseModel):
    """One news article or filing flagged as signal-relevant."""

    title: str
    source: str
    published_at: datetime
    url: HttpUrl | None = None
    summary: str = Field(description="Agent-written one-sentence takeaway.")
    tickers: list[str] = Field(default_factory=list)
    sentiment: NewsSentiment = "neutral"
    signal_strength: float = Field(ge=0.0, le=1.0, default=0.5)


class NewsDigest(BaseModel):
    """Aggregated news analysis fed into the regime + hypothesis agents."""

    items: list[NewsItem]
    themes: list[str] = Field(description="Recurring themes across the items.")
    regime_signals: list[str] = Field(
        default_factory=list,
        description="Signals that could shift the macro regime classification.",
    )
    as_of: datetime
