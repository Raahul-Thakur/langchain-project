"""Physics Q&A agent with analysis-tool grounding."""

from __future__ import annotations

import json
import logging
import time

from app.agents.llm_client import OpenAICompatibleLLM
from app.prompts.qa_prompts import SYSTEM_PROMPT, USER_TEMPLATE
from app.schemas import AnalysisResult, QAResult

logger = logging.getLogger(__name__)


class PhysicsQAAgent:
    """Answer physics questions using computed analysis outputs."""

    def __init__(self, llm: OpenAICompatibleLLM) -> None:
        self.llm = llm

    def _fallback(self, question: str, analysis: AnalysisResult) -> QAResult:
        q = question.lower()
        cited: dict[str, float | str | bool] = {}
        if "energy" in q:
            cited = {
                "relative_energy_drift": analysis.energy.relative_drift,
                "rms_drift": analysis.energy.rms_drift,
            }
            answer = (
                "Energy is approximately conserved if the relative drift is small. "
                f"Here, drift={analysis.energy.relative_drift:.3e}."
            )
            steps = [
                "Read total energy drift metric.",
                "Compare drift against acceptable threshold (~1e-3 to 1e-2).",
                "Conclude conservation quality.",
            ]
        elif "stable" in q:
            cited = {"distance_cv": analysis.stability.distance_cv, "is_stable": analysis.stability.is_stable}
            answer = (
                f"Stability flag is {analysis.stability.is_stable} with distance CV "
                f"{analysis.stability.distance_cv:.3f}."
            )
            steps = [
                "Inspect pairwise-distance variation (CV).",
                "Use CV and bounded radius heuristic to classify stability.",
                "Return grounded conclusion.",
            ]
        else:
            cited = {
                "eccentricity": analysis.orbital.eccentricity if analysis.orbital.eccentricity is not None else "N/A"
            }
            answer = "The result depends on force model parameters; use parameter sweeps for sensitivity."
            steps = [
                "Map question to available diagnostics.",
                "Select relevant cited values.",
                "Provide constrained interpretation with caveats.",
            ]
        return QAResult(question=question, answer=answer, cited_values=cited, reasoning_steps=steps)

    def answer(self, question: str, simulation_name: str, analysis: AnalysisResult) -> tuple[QAResult, float]:
        """Answer a question using analysis-grounded context."""

        start = time.perf_counter()
        prompt = USER_TEMPLATE.format(
            question=question,
            simulation_name=simulation_name,
            analysis_json=analysis.model_dump_json(indent=2),
        )
        try:
            raw = self.llm.generate(SYSTEM_PROMPT, prompt)
            obj = json.loads(raw)
            if "fallback" in obj:
                result = self._fallback(question, analysis)
            else:
                result = QAResult(**obj)
        except Exception as exc:  # noqa: BLE001
            logger.warning("QA LLM call failed; using fallback. Error: %s", exc)
            result = self._fallback(question, analysis)
        latency = time.perf_counter() - start
        return result, latency

