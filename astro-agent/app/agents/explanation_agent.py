"""Plain-English explanation agent."""

from __future__ import annotations

import json
import logging
import time

from app.agents.llm_client import OpenAICompatibleLLM
from app.prompts.explanation_prompts import SYSTEM_PROMPT, USER_TEMPLATE
from app.schemas import AnalysisResult, ExplanationResult

logger = logging.getLogger(__name__)


class ExplanationAgent:
    """Generate audience-adjusted explanation for simulation outcomes."""

    def __init__(self, llm: OpenAICompatibleLLM) -> None:
        self.llm = llm

    def _fallback(self, simulation_name: str, verbosity: str, analysis: AnalysisResult) -> ExplanationResult:
        energy = analysis.energy
        stability = analysis.stability
        orbital = analysis.orbital
        level_note = {
            "beginner": "This system shows how gravity shapes motion over time.",
            "intermediate": "The trajectory follows expected gravitational dynamics with measurable drift.",
            "expert": "Hamiltonian behavior is approximated with bounded numerical error from discrete integration.",
        }.get(verbosity, "The simulation behavior is summarized from computed diagnostics.")
        text = (
            f"{level_note} Relative energy drift is {energy.relative_drift:.3e}, "
            f"stability CV is {stability.distance_cv:.3f}, and eccentricity is "
            f"{orbital.eccentricity if orbital.eccentricity is not None else 'N/A'}."
        )
        return ExplanationResult(
            verbosity=verbosity,
            key_behaviors=[
                f"Energy drift remained at {energy.relative_drift:.3e}.",
                f"Stability classification: {'stable' if stability.is_stable else 'potentially unstable'}.",
            ],
            assumptions=[
                "Newtonian gravity with fixed G in simulation units.",
                "No relativistic corrections.",
            ],
            anomalies=(["Energy drift exceeds 1e-2; consider reducing dt."] if energy.relative_drift > 1e-2 else []),
            explanation=text,
        )

    def explain(self, simulation_name: str, analysis: AnalysisResult, verbosity: str = "intermediate") -> tuple[ExplanationResult, float]:
        """Return explanation result and agent latency seconds."""

        start = time.perf_counter()
        prompt = USER_TEMPLATE.format(
            simulation_name=simulation_name,
            verbosity=verbosity,
            analysis_json=analysis.model_dump_json(indent=2),
        )
        try:
            raw = self.llm.generate(SYSTEM_PROMPT, prompt)
            obj = json.loads(raw)
            if "fallback" in obj:
                result = self._fallback(simulation_name, verbosity, analysis)
            else:
                result = ExplanationResult(**obj)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Explanation LLM call failed; using fallback. Error: %s", exc)
            result = self._fallback(simulation_name, verbosity, analysis)
        latency = time.perf_counter() - start
        return result, latency

