"""Schema round-trip tests — no network, no API keys needed."""

from __future__ import annotations

from datetime import date, datetime, timezone

from alpha_agents.schemas import (
    AgentEvent,
    BacktestResult,
    CriticReview,
    Hypothesis,
    InvestmentMemo,
    MacroBrief,
    MacroIndicator,
    MemoSection,
    NewsDigest,
    NewsItem,
    RunState,
)


def test_macro_brief_roundtrip() -> None:
    brief = MacroBrief(
        regime="disinflation",
        confidence=0.7,
        indicators=[MacroIndicator(
            series_id="CPIAUCSL", label="CPI", latest_value=310.2,
            latest_date=date(2026, 3, 1), change_1y=0.032,
        )],
        summary="Inflation rolling over, growth resilient.",
        risks=["sticky services inflation"],
        opportunities=["duration"],
        as_of=date(2026, 4, 1),
    )
    dumped = brief.model_dump_json()
    restored = MacroBrief.model_validate_json(dumped)
    assert restored == brief


def test_run_state_records_events() -> None:
    state = RunState(question="x", universe=["AAPL"])
    state.record("macro", "start", foo="bar")
    state.record("macro", "end")
    assert len(state.events) == 2
    assert all(isinstance(e, AgentEvent) for e in state.events)
    assert state.events[0].payload == {"foo": "bar"}


def test_investment_memo_minimal() -> None:
    memo = InvestmentMemo(
        title="Test",
        as_of=date.today(),
        regime="disinflation",
        thesis="Short thesis.",
        recommendation="overweight",
        conviction=0.6,
        sections=[MemoSection(heading="H", body="B")],
        key_risks=["r1"],
    )
    assert memo.recommendation == "overweight"
    assert 0 <= memo.conviction <= 1


def test_backtest_and_critic_shapes() -> None:
    bt = BacktestResult(
        hypothesis_name="mom",
        start=date(2024, 1, 1), end=date(2025, 1, 1),
        total_return=0.15, annualized_return=0.15,
        annualized_vol=0.18, sharpe=0.83,
        max_drawdown=-0.12, num_trades=250,
    )
    review = CriticReview(
        hypothesis_name="mom", verdict="promising",
        concerns=["small sample"], overfitting_risk=0.3,
        summary="ok",
    )
    assert bt.sharpe > 0
    assert review.verdict in {"promising", "mixed", "reject"}


def test_news_digest_shape() -> None:
    digest = NewsDigest(
        items=[NewsItem(
            title="Fed holds rates",
            source="reuters",
            published_at=datetime.now(timezone.utc),
            url=None,
            summary="Held at 5.25%.",
            sentiment="neutral",
        )],
        themes=["rate pause"],
        as_of=datetime.now(timezone.utc),
    )
    assert digest.items[0].sentiment == "neutral"


def test_hypothesis_params_coerce() -> None:
    hyp = Hypothesis(
        name="mom-63", kind="momentum", universe=["AAPL", "MSFT"],
        rationale="trend", rules="top decile quarterly",
        params={"lookback": 63, "top_n": 3},
        start=date(2020, 1, 1), end=date(2024, 1, 1),
    )
    assert hyp.params["lookback"] == 63
