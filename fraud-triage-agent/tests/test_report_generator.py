from __future__ import annotations

from pathlib import Path

from app.models.schemas import ExplanationFactor, ExplanationResult, InvestigatorGuidance, RecommendedAction, RiskScoreResult, TransactionRecord
from app.pipelines.report_generator import ReportGenerator


def test_report_generator_creates_markdown(tmp_path: Path) -> None:
    txn = TransactionRecord(
        transaction_id="TXN_TEST_001",
        user_id="U001",
        timestamp="2025-01-01T00:00:00Z",
        amount=500.0,
        currency="USD",
        merchant_id="M1",
        merchant_category="electronics",
        user_country="US",
        transaction_country="GB",
        user_home_lat=10.0,
        user_home_lon=20.0,
        transaction_lat=11.0,
        transaction_lon=21.0,
        device_trust_score=0.4,
        chargeback_history_count=1,
        account_age_days=80,
    )
    score = RiskScoreResult(transaction_id=txn.transaction_id, risk_score=0.83, high_risk_flag=True, model_version="v1")
    explanation = ExplanationResult(
        transaction_id=txn.transaction_id,
        top_factors=[
            ExplanationFactor(
                feature="geo_mismatch",
                value=1.0,
                contribution=0.5,
                direction="increase",
                description="Country mismatch",
            )
        ],
        disclaimer="Test disclaimer",
    )
    guidance = InvestigatorGuidance(
        transaction_id=txn.transaction_id,
        case_summary="High-risk cross-border transaction.",
        key_risk_signals=["Cross-border mismatch", "Low trust device"],
        recommended_action=RecommendedAction.REVIEW,
        confidence=0.76,
        missing_information_checklist=["Check OTP logs"],
        human_in_the_loop_required=True,
    )

    path = ReportGenerator(tmp_path).generate(txn, score, explanation, guidance, ["Case opened", "Scored"])

    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "Fraud Investigation Case File" in text
    assert txn.transaction_id in text
