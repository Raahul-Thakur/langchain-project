"""Markdown report generator for investigator case files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.models.schemas import ExplanationResult, InvestigatorGuidance, RiskScoreResult, TransactionRecord


class ReportGenerator:
    """Build and persist a case report in markdown format."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        transaction: TransactionRecord,
        score: RiskScoreResult,
        explanation: ExplanationResult,
        guidance: InvestigatorGuidance,
        audit_events: list[str],
    ) -> Path:
        output_path = self.reports_dir / f"case_{transaction.transaction_id}.md"
        factors_md = "\n".join(
            [
                f"- **{factor.feature}**: value={factor.value:.4f}, contribution={factor.contribution:.4f} ({factor.direction})"
                for factor in explanation.top_factors
            ]
        )
        missing_info_md = "\n".join([f"- {item}" for item in guidance.missing_information_checklist])
        signals_md = "\n".join([f"- {item}" for item in guidance.key_risk_signals])
        audit_md = "\n".join([f"- {item}" for item in audit_events])

        report = f"""# Fraud Investigation Case File: {transaction.transaction_id}

Generated: {datetime.utcnow().isoformat()}Z

## Transaction Summary
- User ID: {transaction.user_id}
- Timestamp: {transaction.timestamp.isoformat()}
- Amount: {transaction.amount:.2f} {transaction.currency}
- Merchant: {transaction.merchant_id} ({transaction.merchant_category})
- Country Pair: profile={transaction.user_country}, txn={transaction.transaction_country}

## Model Risk Score
- Score: **{score.risk_score:.4f}**
- High-Risk Flag: **{score.high_risk_flag}**
- Model Version: `{score.model_version}`
- Decision Support Notice: Recommendation only. Analyst approval required before action.

## Top Risk Factors
{factors_md}

## Behavioral Analysis
- Chargeback History Count: {transaction.chargeback_history_count}
- Account Age Days: {transaction.account_age_days}
- Explanation Disclaimer: {explanation.disclaimer}

## Investigator Guidance
- Recommended Action (non-autonomous): **{guidance.recommended_action.value}**
- Confidence: **{guidance.confidence:.2f}**
- Human-In-The-Loop Required: **{guidance.human_in_the_loop_required}**

### Case Summary
{guidance.case_summary}

### Key Risk Signals
{signals_md}

### Missing Information Checklist
{missing_info_md}

## Audit Trail
{audit_md}
"""
        output_path.write_text(report, encoding="utf-8")
        return output_path
