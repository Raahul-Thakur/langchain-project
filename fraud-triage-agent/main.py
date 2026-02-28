"""CLI entrypoint for running a sample fraud triage case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.models.schemas import TransactionRecord
from app.pipelines.triage_pipeline import FraudTriagePipeline


def sample_transaction() -> TransactionRecord:
    return TransactionRecord(
        transaction_id="TXN_PORTFOLIO_0001",
        user_id="U00077",
        timestamp="2025-03-12T10:14:00Z",
        amount=1299.95,
        currency="USD",
        merchant_id="M0312",
        merchant_category="electronics",
        user_country="US",
        transaction_country="BR",
        user_home_lat=37.7749,
        user_home_lon=-122.4194,
        transaction_lat=-23.5505,
        transaction_lon=-46.6333,
        device_trust_score=0.23,
        chargeback_history_count=2,
        account_age_days=67,
    )


def run_demo(question: str | None = None) -> None:
    pipeline = FraudTriagePipeline(reports_dir=Path("reports"))
    txn = sample_transaction()
    result = pipeline.run_case(txn)

    print("=== TRIAGE RESULT ===")
    print(json.dumps(result["score"].model_dump(), indent=2))
    print("=== GUIDANCE ===")
    print(json.dumps(result["guidance"].model_dump(), indent=2))
    print(f"Report saved to: {result['report_path']}")

    if question:
        qa = pipeline.ask_case_question(question=question, transaction=txn)
        print("=== CASE Q&A ===")
        print(json.dumps(qa.model_dump(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud Detection Triage Agent")
    parser.add_argument("--question", type=str, default=None, help="Ask a natural-language question about the sample case")
    parser.add_argument("--serve", action="store_true", help="Launch FastAPI server")
    args = parser.parse_args()

    if args.serve:
        import uvicorn

        uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
        return

    run_demo(question=args.question)


if __name__ == "__main__":
    main()
