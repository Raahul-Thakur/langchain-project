"""Natural-language case Q&A agent with tool-driven metrics."""

from __future__ import annotations

from app.agents.llm_client import LLMClient
from app.models.schemas import QAResponse, TransactionRecord
from app.prompts.templates import QA_SYSTEM_PROMPT
from app.tools.fraud_tools import FraudTools


class CaseQAAgent:
    """LangChain-style orchestrator that gathers tool facts before LLM response."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.tools = FraudTools()

    def answer(
        self,
        question: str,
        transaction: TransactionRecord,
        transactions_df,
        risk_score: float,
        behavior_deviation_z: float,
    ) -> QAResponse:
        history_metrics = self.tools.compare_to_user_history(
            transactions_df,
            user_id=transaction.user_id,
            amount=transaction.amount,
        )
        velocity_metrics = self.tools.velocity_snapshot(
            transactions_df,
            user_id=transaction.user_id,
            as_of=transaction.timestamp,
        )
        first_party_signal = self.tools.first_party_fraud_likelihood(
            transaction.chargeback_history_count,
            behavior_deviation_z,
        )

        metric_context = {
            "risk_score": round(float(risk_score), 4),
            "behavior_deviation_z": round(float(behavior_deviation_z), 4),
            "first_party_fraud_likelihood": first_party_signal,
            **{k: round(float(v), 4) for k, v in {**history_metrics, **velocity_metrics}.items()},
        }

        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Transaction: {transaction.model_dump(mode='json')}\n"
                    f"Metrics: {metric_context}\n"
                    "Answer directly and cite metrics by name."
                ),
            },
        ]
        answer = self.llm_client.chat(messages, temperature=0.0)
        if not answer.strip():
            answer = "Insufficient model output. Please review computed metrics directly."

        unresolved: list[str] = []
        if "likely" in question.lower() and metric_context["first_party_fraud_likelihood"] == "unknown":
            unresolved.append("Insufficient prior behavior signals to classify first-party fraud likelihood.")

        return QAResponse(
            transaction_id=transaction.transaction_id,
            question=question,
            answer=answer,
            cited_metrics=metric_context,
            unresolved_items=unresolved,
        )
