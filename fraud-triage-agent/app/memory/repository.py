"""Repository functions for case memory and audit trail."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.memory.db import CaseAudit


def _serialize(payload: object) -> str:
    if is_dataclass(payload):
        return json.dumps(asdict(payload), default=str)
    if hasattr(payload, "model_dump"):
        return json.dumps(payload.model_dump(), default=str)
    return json.dumps(payload, default=str)


def save_audit_event(
    session: Session,
    transaction_id: str,
    event_type: str,
    payload: object,
    risk_score: float,
    recommended_action: str,
    human_review_required: bool = True,
) -> None:
    entry = CaseAudit(
        transaction_id=transaction_id,
        event_type=event_type,
        event_payload=_serialize(payload),
        risk_score=risk_score,
        recommended_action=recommended_action,
        human_review_required=human_review_required,
    )
    session.add(entry)
    session.commit()


def fetch_case_history(session: Session, transaction_id: str) -> list[CaseAudit]:
    stmt = select(CaseAudit).where(CaseAudit.transaction_id == transaction_id).order_by(CaseAudit.created_at.asc())
    return list(session.scalars(stmt))
