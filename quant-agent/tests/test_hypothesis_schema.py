from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import TradeHypothesis


def test_hypothesis_schema_accepts_valid_payload() -> None:
    item = TradeHypothesis(
        asset="SPY",
        direction="long",
        rationale="Trend and macro alignment",
        risk_factors=["policy surprise"],
        holding_period_days=10,
    )
    assert item.direction == "long"


def test_hypothesis_schema_rejects_invalid_direction() -> None:
    with pytest.raises(ValidationError):
        TradeHypothesis(
            asset="SPY",
            direction="flat",
            rationale="invalid",
            risk_factors=[],
            holding_period_days=10,
        )
