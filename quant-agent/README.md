# Autonomous Quant Research Assistant Agent

Production-grade Python project for autonomous daily quantitative research.

## Overview

This system runs a full daily quant workflow:

1. Pulls market OHLCV data with caching/fallbacks
2. Fetches and summarizes macro news into structured signals
3. Generates structured trade hypotheses via LLM + schema validation
4. Runs vectorized backtests (long/short, costs, slippage)
5. Produces a daily institutional-style markdown brief in `reports/YYYY-MM-DD.md`

Built for extensibility, observability, and portfolio presentation quality.

## Architecture

```text
                     +-----------------------------+
                     |   main.py / FastAPI /run    |
                     +--------------+--------------+
                                    |
                     +--------------v--------------+
                     | AutonomousQuantResearchAgent |
                     +------+-----------+----------+
                            |           |
          +-----------------+           +------------------+
          |                                        |
+---------v---------+                     +--------v---------+
| MarketDataTool    |                     | MacroNewsTool    |
| - yfinance        |                     | - headline fetch |
| - local cache     |                     | - LLM summary    |
+---------+---------+                     +--------+---------+
          |                                        |
          +-----------------+  +------------------+
                            |  |
                     +------v--v-------------------+
                     | TradeHypothesisGenerator     |
                     | - structured JSON schema     |
                     +--------------+---------------+
                                    |
                     +--------------v---------------+
                     | VectorizedBacktester         |
                     | - no slow loops              |
                     +--------------+---------------+
                                    |
                     +--------------v---------------+
                     | DailyResearchPipeline        |
                     | - markdown report writer     |
                     +------------------------------+
```

## Project Structure

```text
quant-agent/
├── app/
│   ├── agents/
│   ├── tools/
│   ├── backtesting/
│   ├── data/
│   ├── memory/
│   ├── prompts/
│   ├── pipelines/
│   └── eval/
├── tests/
├── configs/
├── reports/
├── main.py
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a Python 3.11+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment:

```bash
cp .env.example .env
# Fill OPENAI_API_KEY and optional LANGSMITH_API_KEY
```

4. Optional YAML overrides in `configs/config.yaml`.

## Run

Generate the daily research brief:

```bash
python main.py --config configs/config.yaml
```

Run as API service:

```bash
python main.py --serve --host 0.0.0.0 --port 8000
```

API endpoints:

- `GET /health`
- `POST /run` (executes full workflow and returns metrics + report path)

## Testing

```bash
pytest -q
```

Includes unit tests for:

- market data fetch/cache behavior
- vectorized backtester correctness
- hypothesis schema validation

## Evaluation Hooks

Tracked metrics include:

- hypothesis validity rate
- backtest runtime (ms)
- report generation latency (ms)

Designed for logging and future LangSmith trace enrichment.

## Example Report Snippet

```markdown
# Daily Quant Research Brief - 2026-02-24

## Market Overview
- Coverage universe: SPY, QQQ, TLT

## Macro Summary
- Sentiment: neutral
- Themes: policy uncertainty, rates repricing

## Trade Hypotheses
1. **SPY** | long | hold 10d
   - Rationale: momentum persistence with stable volatility regime

## Backtest Results
- SPY: cumret=4.15%, sharpe=1.22, mdd=-3.10%, win=54.00%
```

## Production Notes

- Typed models via Pydantic
- Config via YAML + `.env`
- Provider-agnostic LLM bootstrap through LangChain
- Graceful fallbacks for data and LLM failures
- Structured logging in all critical paths

## Future Improvements

- Multi-asset portfolio optimization layer
- Streamlit visualization dashboard
- richer LangSmith trace metadata + eval datasets
- walk-forward validation and regime clustering
- broker/execution simulator integration
