# F1 Strategy Analysis Agent

Production-grade AI + quantitative strategy analysis system for Formula 1 race strategy evaluation.

## Motivation
Race strategy is a constrained optimization problem under uncertain degradation, pit lane loss, traffic, and tyre lifecycle effects.  
This project packages data ingestion, vectorized simulation, and LLM-assisted strategic interpretation into one modular workflow suitable for portfolio and extension into team-grade tooling.

## Features
- FastF1 race ingestion with local cache and normalized lap/stint/pit DataFrames
- Vectorized tire degradation modeling by compound (Soft/Medium/Hard)
- Vectorized one-stop and two-stop pit strategy simulation
- LLM insight generator with structured JSON outputs
- Natural language Q&A agent with logged tool usage
- Markdown strategy briefing report generation with matplotlib charts
- Evaluation hooks for runtime, latency, and strategy consistency
- Unit tests for ingestion, degradation model, and simulator
- Optional FastAPI endpoints for `/analyze` and `/ask`

## Architecture
```text
                    +----------------------+
                    |  FastF1 Data Source  |
                    +----------+-----------+
                               |
                               v
+----------------+    +----------------------+    +-------------------------+
| Data Loader    +--->+ Degradation Model    +--->+ Vectorized Simulator    |
| (laps/stints)  |    | (fit + predict)      |    | (1-stop / 2-stop grid)  |
+-------+--------+    +----------+-----------+    +------------+------------+
        |                        |                             |
        |                        +--------------+              |
        |                                       |              v
        |                                       |    +----------------------+
        |                                       +--->+ Insight Generator    |
        |                                            | (LLM JSON summary)   |
        |                                            +----------+-----------+
        |                                                       |
        v                                                       v
+----------------+                                    +----------------------+
| QA Agent       |<-----------------------------------+ Report Pipeline      |
| (tool routing) |                                    | (plots + markdown)   |
+----------------+                                    +----------------------+
```

## Project Structure
```text
f1-strategy-agent/
├── app/
│   ├── agents/
│   ├── data/
│   ├── simulation/
│   ├── tools/
│   ├── prompts/
│   └── pipelines/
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
3. Copy env template:
   ```bash
   cp configs/.env.example .env
   ```
4. Set `LLM_API_KEY` (and optionally `LLM_BASE_URL`) for OpenAI-compatible providers.

## Usage
### CLI analysis + report
```bash
python main.py --year 2024 --gp Bahrain --start-position 6 --start-compound MEDIUM
```
Report output:
```text
reports/2024_Bahrain.md
reports/assets/2024_Bahrain_degradation.png
reports/assets/2024_Bahrain_stints.png
reports/assets/2024_Bahrain_strategies.png
```

### Ask a strategy question in CLI run
```bash
python main.py --year 2024 --gp Bahrain --question "Could a two-stop have beaten the winner?"
```

### FastAPI mode
```bash
python main.py --api --host 127.0.0.1 --port 8000
```
Then:
- `POST /analyze`
- `POST /ask`

## Example Report Excerpt
```markdown
## Best Strategy Simulation
- Strategy: `one_stop_21`
- Total time: `5159.42s`
- Predicted finish: `P4`
- Pit laps: `[21]`
```

## Model Assumptions
- Tire degradation follows a per-compound quadratic delta model.
- Pit stop adds fixed `pit_loss_sec`.
- Undercut modeled as a small deterministic gain on fresh-tyre phase.
- Position prediction is approximate via time-gap-to-position conversion.

## Testing
```bash
pytest -q
```

## Known Limitations
- No explicit safety car or VSC phase modeling in base pipeline.
- Position model is approximate; no full multi-car state dynamics.
- LLM responses depend on external provider quality and availability.
- FastF1 ingestion depends on event naming consistency and data completeness.

## Future Improvements
- Monte Carlo uncertainty simulation for tyre deg and pit loss
- Safety car scenario branching
- Multi-driver coupled strategy game modeling
- Streamlit dashboard with interactive scenario controls
- Cross-race memory store for strategy priors

