"""Macro-intelligence output schemas."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

RegimeLabel = Literal[
    "risk-on-expansion",
    "risk-on-late-cycle",
    "risk-off-contraction",
    "risk-off-recession",
    "stagflation",
    "disinflation",
    "crisis",
    "transition",
]


class MacroIndicator(BaseModel):
    """One macro time-series snapshot."""

    series_id: str = Field(description="FRED series id or similar.")
    label: str
    latest_value: float
    latest_date: date
    change_1m: float | None = None
    change_3m: float | None = None
    change_1y: float | None = None
    source: str = "FRED"


class MacroBrief(BaseModel):
    """Structured regime classification emitted by the regime synthesizer."""

    regime: RegimeLabel
    confidence: float = Field(ge=0.0, le=1.0)
    indicators: list[MacroIndicator]
    summary: str = Field(description="One-paragraph narrative fit for an investor memo.")
    risks: list[str] = Field(default_factory=list, description="Key downside scenarios.")
    opportunities: list[str] = Field(default_factory=list)
    as_of: date
