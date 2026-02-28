"""Optional FastAPI service for simulation orchestration."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import get_config
from app.pipelines.orchestration import AstroAgentOrchestrator
from app.schemas import PipelineResult, QAResult, SimulationRequest

app = FastAPI(title="Astrophysics Simulation Explainer Agent", version="1.0.0")
orchestrator = AstroAgentOrchestrator(get_config())


@app.get("/simulations", response_model=list[str])
def list_simulations() -> list[str]:
    """List all available built-in and user-loaded simulations."""

    return orchestrator.available_simulations()


@app.post("/run", response_model=PipelineResult)
def run_simulation(request: SimulationRequest) -> PipelineResult:
    """Run full pipeline for selected simulation."""

    try:
        return orchestrator.run_full_pipeline(
            simulation_name=request.simulation_name,
            parameters=request.parameters,
            verbosity=request.verbosity,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/qa", response_model=QAResult)
def ask_question(question: str) -> QAResult:
    """Ask a physics question about the latest simulation run."""

    try:
        return orchestrator.answer_question(question)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

