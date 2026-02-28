"""FastAPI service exposing scoring and triage endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.models.schemas import TransactionRecord
from app.pipelines.triage_pipeline import FraudTriagePipeline

app = FastAPI(title="Fraud Detection Triage Agent", version="0.1.0")
pipeline = FraudTriagePipeline(reports_dir="reports")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/triage")
def triage(transaction: TransactionRecord) -> dict:
    try:
        result = pipeline.run_case(transaction)
        return {
            "risk_score": result["score"].model_dump(),
            "explanation": result["explanation"].model_dump(),
            "guidance": result["guidance"].model_dump(),
            "report_path": result["report_path"],
            "human_in_the_loop": result["human_in_the_loop"],
            "disclaimer": result["disclaimer"],
            "latency_ms": result["latency_ms"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
def ask(transaction: TransactionRecord, question: str) -> dict:
    try:
        qa = pipeline.ask_case_question(question=question, transaction=transaction)
        return qa.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
