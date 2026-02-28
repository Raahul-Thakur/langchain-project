"""Shared pydantic schemas for orchestration and API IO."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SimulationRequest(BaseModel):
    """Request to run a simulation."""

    simulation_name: str = Field(..., description="Registered simulation key.")
    parameters: dict[str, Any] = Field(default_factory=dict)
    verbosity: str = Field(default="intermediate")


class SimulationRunMeta(BaseModel):
    """Runtime metadata from the simulation runner."""

    simulation_name: str
    runtime_seconds: float
    success: bool
    error: str | None = None


class EnergyMetrics(BaseModel):
    """Energy conservation diagnostics."""

    initial_total_energy: float
    final_total_energy: float
    relative_drift: float
    rms_drift: float


class OrbitalMetrics(BaseModel):
    """Primary orbital metrics."""

    semi_major_axis: float | None = None
    eccentricity: float | None = None
    period_estimate: float | None = None


class StabilityMetrics(BaseModel):
    """System stability summary."""

    mean_pairwise_distance: float
    distance_cv: float
    max_radius: float
    is_stable: bool


class AnalysisResult(BaseModel):
    """Computed simulation diagnostics."""

    energy: EnergyMetrics
    orbital: OrbitalMetrics
    stability: StabilityMetrics
    summary_stats: dict[str, float]


class ExplanationResult(BaseModel):
    """Plain-English simulation interpretation."""

    verbosity: str
    key_behaviors: list[str]
    assumptions: list[str]
    anomalies: list[str]
    explanation: str


class QAResult(BaseModel):
    """Physics question-answer output."""

    question: str
    answer: str
    cited_values: dict[str, float | str | bool]
    reasoning_steps: list[str]


class PipelineResult(BaseModel):
    """End-to-end run output."""

    timestamp_utc: datetime
    run_meta: SimulationRunMeta
    analysis: AnalysisResult
    explanation: ExplanationResult
    figure_paths: dict[str, str]
    report_path: str
    evaluation_metrics: dict[str, float]

