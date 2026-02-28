"""Generate investigator guidance from model score and explanation factors."""

from __future__ import annotations

from app.agents.llm_client import LLMClient
from app.models.schemas import ExplanationResult, InvestigatorGuidance, RecommendedAction, RiskScoreResult, TransactionRecord
from app.prompts.templates import INVESTIGATOR_SYSTEM_PROMPT


class InvestigatorAssistant:
    """Produces investigator-ready recommendation drafts with safeguards."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def generate(
        self,
        transaction: TransactionRecord,
        score: RiskScoreResult,
        explanation: ExplanationResult,
        user_history_summary: dict[str, float],
    ) -> InvestigatorGuidance:
        prompt_payload = {
            "transaction": transaction.model_dump(mode="json"),
            "score": score.model_dump(),
            "explanation": explanation.model_dump(),
            "user_history_summary": user_history_summary,
            "policy": {
                "high_risk_threshold": 0.75,
                "review_threshold": 0.45,
                "human_in_the_loop": True,
                "no_auto_blocking": True,
            },
        }

        messages = [
            {"role": "system", "content": INVESTIGATOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Generate structured investigator guidance from this case payload: "
                    f"{prompt_payload}"
                ),
            },
        ]
        response_text = self.llm_client.chat(messages)

        try:
            data = self.llm_client.extract_json(response_text)
        except Exception:
            data = {}

        action = str(data.get("recommended_action", "review")).lower()
        if action not in {"approve", "review", "block"}:
            action = "review"

        # Enforce human-in-the-loop safeguards regardless of model output.
        return InvestigatorGuidance(
            transaction_id=transaction.transaction_id,
            case_summary=str(data.get("case_summary", "Case requires analyst review based on model risk indicators.")),
            key_risk_signals=[str(x) for x in data.get("key_risk_signals", ["Elevated fraud score"])] or ["Elevated fraud score"],
            recommended_action=RecommendedAction(action),
            confidence=float(data.get("confidence", min(0.95, max(0.05, score.risk_score)))),
            missing_information_checklist=[
                str(x)
                for x in data.get(
                    "missing_information_checklist",
                    ["Verify cardholder authentication outcome", "Review linked-account device graph"],
                )
            ],
            human_in_the_loop_required=True,
        )
