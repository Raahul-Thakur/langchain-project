# Astrophysics Simulation Explainer Agent

Production-quality Python project for running astrophysics simulations, generating diagnostics and figures, and producing scientifically grounded natural-language explanations plus physics Q&A.

## Motivation

Computational astrophysics workflows often fragment into separate scripts for simulation, diagnostics, visualization, and interpretation. This project unifies those steps behind an extensible agent pipeline with a strict simulation interface so researchers can plug in their own simulation code while preserving reproducibility and observability.

## Features

- Built-in simulations:
  - `two_body` (symplectic velocity-Verlet)
  - `n_body_mini` (leapfrog kick-drift-kick)
  - `orbital_decay` (gravity + drag split-step)
- User-pluggable simulation interface (`BaseSimulation`)
- Vectorized scientific analysis:
  - energy conservation diagnostics
  - orbital parameters
  - stability metrics
  - summary statistics
- Publication-style Matplotlib plots:
  - trajectory
  - energy vs time
  - phase space
  - distance vs time
  - optional 3D projection
- Plain-English explanation agent with verbosity control:
  - beginner / intermediate / expert
- Physics Q&A agent grounded in computed metrics
- Automated markdown research-note report generation
- FastAPI endpoints for serving runs and Q&A
- Evaluation hooks:
  - simulation runtime
  - numerical error
  - agent latency
  - explanation consistency
- Stretch feature:
  - Monte Carlo parameter sweep utility (CSV output)

## Architecture (ASCII)

```text
            +-------------------------------+
            |      AstroAgentOrchestrator   |
            +-------------------------------+
                | run_full_pipeline()
                v
  +---------------------+     +---------------------+
  |   SimulationRegistry|-->--|   SimulationRunner  |
  +---------------------+     +---------------------+
                |                       |
                | SimulationData        v
                |              +---------------------+
                +------------->|  SimulationAnalyzer |
                               +---------------------+
                                         |
                                         v
                               +---------------------+
                               |  SimulationPlotter  |
                               +---------------------+
                                         |
                +------------------------+----------------------+
                v                                               v
      +---------------------+                         +---------------------+
      | ExplanationAgent    |                         | PhysicsQAAgent      |
      +---------------------+                         +---------------------+
                |                                               |
                +------------------------+----------------------+
                                         v
                               +---------------------+
                               |   ReportGenerator   |
                               +---------------------+
                                         |
                                         v
                           reports/<simulation>_<timestamp>.md
```

## Project Structure

```text
astro-agent/
├── app/
│   ├── agents/
│   ├── simulations/
│   ├── analysis/
│   ├── visualization/
│   ├── tools/
│   ├── prompts/
│   └── pipelines/
├── user_simulations/
├── tests/
├── reports/
├── configs/
├── main.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `configs/default.env.example` to `.env` and set:

- `LLM_API_BASE`
- `LLM_API_KEY`
- `LLM_MODEL`

If `LLM_API_KEY` is missing, deterministic local fallbacks are used for explanation/Q&A.

## Usage

### 1) CLI Run

```bash
python main.py --simulation two_body --verbosity expert
```

Optional params file:

```bash
python main.py --simulation n_body_mini --params configs/n_body_params.json
```

Run and ask a question:

```bash
python main.py --simulation orbital_decay --question "Why does the orbit decay?"
```

### 2) API Mode

```bash
python main.py --api --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /simulations`
- `POST /run`
- `POST /qa?question=Is+energy+conserved%3F`

## Plug In Your Own Simulation

Create a `.py` file in `user_simulations/` with a class inheriting `BaseSimulation`.

Requirements:

- unique `name`
- implement:
  - `default_parameters()`
  - `validate_parameters(parameters)`
  - `run(parameters) -> SimulationData`
- return standardized arrays:
  - `time: (T,)`
  - `positions: (T, N, D)`
  - `velocities: (T, N, D)`
  - `masses: (N,)`

Example: `user_simulations/example_custom_simulation.py`.

## Output Artifacts

- Figures: `reports/figures/*.png`
- Report: `reports/<simulation_name>_<timestamp>.md`
- Metrics trace: `reports/metrics.jsonl`
- Monte Carlo sweep CSV: `reports/monte_carlo_sweep.csv`

## Scientific Assumptions

- Newtonian gravity in arbitrary units by default
- No general relativity corrections
- Finite softening may be used to regularize close encounters
- Integrators are chosen for better long-term stability (symplectic where applicable)

## Limitations

- Defaults use non-dimensional units, not SI units
- Collision handling is simplified (softening, no hard-sphere physics)
- Q&A quality depends on available computed diagnostics and LLM behavior
- For high-precision research, validate against domain-specific solvers and reference datasets

## Future Improvements

- true 3D force models with configurable dimensionality
- GIF/MP4 animation exporter
- uncertainty-aware Bayesian parameter inference
- richer long-horizon stability indicators (Lyapunov exponents, MEGNO)
- persistent memory for cross-run comparative scientific notes

## Testing

```bash
python -m pytest -q
```

Current tests cover:

- simulation output correctness
- energy conservation behavior
- analysis metrics
- visualization file generation

