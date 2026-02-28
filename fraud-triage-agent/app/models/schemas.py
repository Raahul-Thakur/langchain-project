"""Pydantic schemas for triage workflow data contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class RecommendedAction(str, Enum):
    APPROVE = "approve"
    REVIEW = "review"
    BLOCK_RECOMMEND = "block"


class TransactionRecord(BaseModel):
    transaction_id: str
    user_id: str
    timestamp: datetime
    amount: float = Field(ge=0)
    currency: str = "USD"
    merchant_id: str
    merchant_category: str
    user_country: str
    transaction_country: str
    user_home_lat: float
    user_home_lon: float
    transaction_lat: float
    transaction_lon: float
    device_trust_score: float = Field(ge=0, le=1)
    chargeback_history_count: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    is_fraud_label: int | None = Field(default=None, ge=0, le=1)


class RiskScoreResult(BaseModel):
    transaction_id: str
    risk_score: float = Field(ge=0, le=1)
    high_risk_flag: bool
    model_version: str


class ExplanationFactor(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: str
    description: str


class ExplanationResult(BaseModel):
    transaction_id: str
    top_factors: list[ExplanationFactor]
    disclaimer: str


class InvestigatorGuidance(BaseModel):
    transaction_id: str
    case_summary: str
    key_risk_signals: list[str]
    recommended_action: RecommendedAction
    confidence: float = Field(ge=0, le=1)
    missing_information_checklist: list[str]
    human_in_the_loop_required: bool = True


class QAResponse(BaseModel):
    transaction_id: str
    question: str
    answer: str
    cited_metrics: dict[str, float | str]
    unresolved_items: list[str]


class CaseReport(BaseModel):
    transaction_id: str
    created_at: datetime
    risk_score: float
    report_path: str


class EvaluationMetrics(BaseModel):
    precision: float
    recall: float
    false_positive_rate: float
    latency_ms: float
    explanation_consistency: float
