# Fraud Detection Triage Agent

AI-assisted decision-support platform for fraud investigators. It triages flagged transactions, surfaces risk drivers, recommends analyst actions, and produces investigator-ready reports with audit traces.

## Why This Exists
Fraud ops teams often receive high volumes of alerts with limited context. Analysts need fast, explainable triage support that improves consistency without automating final enforcement decisions.

## Core Capabilities
- Baseline fraud risk scoring (`0-1`) with modular model replacement path
- Reusable vectorized feature engineering (velocity, behavior deviation, geo mismatch, rolling stats)
- Structured explanation engine with top model factors
- LLM investigator assistant for compliance-friendly guidance drafts
- Natural-language case Q&A agent using tool-derived metrics
- Markdown case report generator with audit trail
- FastAPI endpoints for integration and real-time scoring flows
- SQL-backed case memory and event logging

## Architecture
```text
                +---------------------------+
                | Transaction Ingestion     |
                +-------------+-------------+
                              |
                              v
+----------------+   +----------------------+   +-----------------------+
| Feature Layer  +---> Risk Scoring Model   +---> Explanation Engine   |
| (vectorized)   |   | (LogReg baseline)    |   | (top factor outputs)  |
+--------+-------+   +----------+-----------+   +-----------+-----------+
         |                      |                           |
         v                      v                           v
+----------------+   +----------------------+   +-----------------------+
| Internal Tools |   | Investigator LLM     |   | Case Q&A Agent        |
| (metrics/facts)|   | Assistant            |   | (tool-cited answers)  |
+--------+-------+   +----------+-----------+   +-----------+-----------+
         \___________________________|_______________________/
                                     v
                        +----------------------------+
                        | Report + Audit Persistence |
                        +----------------------------+
```

## Project Structure
```text
fraud-triage-agent/
+-- app/
¦   +-- agents/
¦   +-- models/
¦   +-- scoring/
¦   +-- explanations/
¦   +-- tools/
¦   +-- pipelines/
¦   +-- memory/
¦   +-- prompts/
+-- data/
+-- tests/
+-- reports/
+-- configs/
+-- main.py
+-- requirements.txt
+-- README.md
```

## Quickstart
```bash
cd fraud-triage-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy configs\.env.example .env
python main.py
```

Run API:
```bash
python main.py --serve
```

Run tests:
```bash
pytest -q
```

## Example Transaction
```json
{
  "transaction_id": "TXN_PORTFOLIO_0001",
  "user_id": "U00077",
  "timestamp": "2025-03-12T10:14:00Z",
  "amount": 1299.95,
  "merchant_category": "electronics",
  "user_country": "US",
  "transaction_country": "BR",
  "device_trust_score": 0.23,
  "chargeback_history_count": 2
}
```

## Example Report Output
Generated at: `/reports/case_TXN_PORTFOLIO_0001.md`

Contents include:
- Transaction summary
- Risk score and model version
- Top risk factors with contributions
- Behavioral notes
- Recommended action (`approve` / `review` / `block` recommendation only)
- Human-in-the-loop controls
- Audit trail

## Responsible AI and Compliance
- Human-in-the-loop by design (no autonomous blocking)
- Recommendation output includes confidence and missing-data checklist
- Explanation disclaimer included in every case
- Audit events persisted to SQL database
- Explicit decision-support framing in API and reports

## Evaluation Hooks
`app/pipelines/evaluation.py` includes:
- Precision / Recall
- False Positive Rate
- Agent latency timing helper
- Explanation consistency scoring

## Production Roadmap
1. Replace baseline model with calibrated gradient boosting + feature store
2. Add analyst feedback loop for active learning
3. Introduce streaming ingestion + online feature computation
4. Add dashboard (Streamlit/React) with queue management
5. Expand controls: PII redaction, policy versioning, drift monitoring
6. Add multi-model ensemble and champion/challenger evaluation

## Notes
- Uses OpenAI-compatible API interface; runs in fallback mode when API key is absent.
- This project is intended for portfolio/demo usage and should be hardened before regulated production deployment.
