"""End-to-end fraud triage orchestration pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from app.agents.investigator_assistant import InvestigatorAssistant
from app.agents.llm_client import LLMClient
from app.agents.qa_agent import CaseQAAgent
from app.config import settings
from app.explanations.engine import RiskExplanationEngine
from app.memory.db import build_engine, init_db, make_session_factory
from app.memory.repository import save_audit_event
from app.models.schemas import QAResponse, TransactionRecord
from app.pipelines.evaluation import timed_call
from app.pipelines.report_generator import ReportGenerator
from app.scoring.model import FraudRiskScorer, build_synthetic_training_data
from app.tools.fraud_tools import FraudTools

logger = logging.getLogger(__name__)


class FraudTriagePipeline:
    """Coordinates ingestion, scoring, explanations, guidance, Q&A, and report output."""

    def __init__(self, reports_dir: str | Path = "reports") -> None:
        self.scorer = FraudRiskScorer()
        self.explainer = RiskExplanationEngine()
        self.llm_client = LLMClient(settings.openai_api_base, settings.openai_api_key, settings.openai_model)
        self.assistant = InvestigatorAssistant(self.llm_client)
        self.qa_agent = CaseQAAgent(self.llm_client)
        self.reporter = ReportGenerator(Path(reports_dir))
        self.tools = FraudTools()

        self.training_data = build_synthetic_training_data()
        self.scorer.train(self.training_data)

        engine = build_engine(settings.db_url)
        init_db(engine)
        self.session_factory = make_session_factory(engine)

    def run_case(self, transaction: TransactionRecord, history_df: pd.DataFrame | None = None) -> dict:
        history = history_df if history_df is not None else self.training_data
        combined = pd.concat([history, pd.DataFrame([transaction.model_dump(mode="json")])], ignore_index=True)

        score_results, score_latency = timed_call(self.scorer.score, combined.tail(1))
        score = score_results[0]

        feature_df = self.scorer.engineer.get_feature_matrix(combined.tail(1))
        feature_row = feature_df.iloc[0]
        explanation = self.explainer.explain(
            transaction_id=transaction.transaction_id,
            feature_row=feature_row,
            coefficients=self.scorer.model_coefficients(),
        )

        history_summary = self.tools.compare_to_user_history(history, transaction.user_id, transaction.amount)
        guidance = self.assistant.generate(transaction, score, explanation, history_summary)

        with self.session_factory() as session:
            save_audit_event(
                session,
                transaction_id=transaction.transaction_id,
                event_type="triage_completed",
                payload={
                    "score": score.model_dump(),
                    "explanation": explanation.model_dump(),
                    "guidance": guidance.model_dump(),
                    "score_latency_ms": score_latency,
                },
                risk_score=score.risk_score,
                recommended_action=guidance.recommended_action.value,
                human_review_required=True,
            )

        audit_events = [
            "Transaction ingested",
            "Features engineered",
            f"Risk score computed ({score.risk_score:.4f})",
            "Explanation factors generated",
            "LLM guidance drafted",
            "Audit event persisted",
        ]
        report_path = self.reporter.generate(transaction, score, explanation, guidance, audit_events)

        logger.info("Case processed | transaction_id=%s report=%s", transaction.transaction_id, report_path)
        return {
            "transaction": transaction,
            "score": score,
            "explanation": explanation,
            "guidance": guidance,
            "report_path": str(report_path),
            "latency_ms": score_latency,
            "human_in_the_loop": True,
            "disclaimer": "No automatic blocking. Analyst approval required for final action.",
        }

    def ask_case_question(self, question: str, transaction: TransactionRecord, history_df: pd.DataFrame | None = None) -> QAResponse:
        history = history_df if history_df is not None else self.training_data
        combined = pd.concat([history, pd.DataFrame([transaction.model_dump(mode="json")])], ignore_index=True)
        feature_row = self.scorer.engineer.get_feature_matrix(combined.tail(1)).iloc[0]
        score = self.scorer.score(combined.tail(1))[0]
        return self.qa_agent.answer(
            question=question,
            transaction=transaction,
            transactions_df=combined,
            risk_score=score.risk_score,
            behavior_deviation_z=float(feature_row["behavior_deviation_z"]),
        )
