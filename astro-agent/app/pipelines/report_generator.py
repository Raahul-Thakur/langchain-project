"""Markdown report generation for simulation runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.schemas import AnalysisResult, ExplanationResult, SimulationRunMeta


class ReportGenerator:
    """Generate portfolio-ready markdown reports."""

    def __init__(self, reports_dir: str | Path = "reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def create_report(
        self,
        simulation_name: str,
        parameters: dict[str, float | int | str],
        run_meta: SimulationRunMeta,
        analysis: AnalysisResult,
        explanation: ExplanationResult,
        figure_paths: dict[str, str],
    ) -> str:
        """Create report markdown file and return path."""

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = self.reports_dir / f"{simulation_name}_{stamp}.md"

        param_rows = "\n".join([f"| `{k}` | `{v}` |" for k, v in parameters.items()])
        figure_section = "\n".join([f"- **{k}**: `{v}`" for k, v in figure_paths.items()])
        anomalies = explanation.anomalies if explanation.anomalies else ["None detected."]
        anomalies_block = "\n".join([f"- {item}" for item in anomalies])
        key_behaviors_block = "".join([f"- {x}\n" for x in explanation.key_behaviors])
        assumptions_block = "".join([f"- {x}\n" for x in explanation.assumptions])

        content = f"""# Astrophysics Simulation Research Note

## Simulation
- Name: `{simulation_name}`
- Runtime: `{run_meta.runtime_seconds:.4f} s`
- Success: `{run_meta.success}`

## Parameters
| Parameter | Value |
|---|---|
{param_rows}

## Key Metrics
- Relative energy drift: `{analysis.energy.relative_drift:.3e}`
- RMS energy drift: `{analysis.energy.rms_drift:.3e}`
- Stability CV: `{analysis.stability.distance_cv:.4f}`
- Stable classification: `{analysis.stability.is_stable}`
- Eccentricity: `{analysis.orbital.eccentricity}`
- Semi-major axis: `{analysis.orbital.semi_major_axis}`

## Figures
{figure_section}

## Plain-English Explanation ({explanation.verbosity})
{explanation.explanation}

### Key Behaviors
{key_behaviors_block}

### Assumptions
{assumptions_block}

### Anomalies
{anomalies_block}

## Scientific Interpretation
The metrics suggest whether numerical integration remained stable and physically plausible
for the chosen timestep and force model. Where drift or instability is elevated, reduce `dt`,
increase softening only if collision regularization is needed, and rerun parameter sweeps.
"""
        report_path.write_text(content, encoding="utf-8")
        return str(report_path)
