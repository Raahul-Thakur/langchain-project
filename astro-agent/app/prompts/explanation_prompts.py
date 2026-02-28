"""Prompt templates for plain-English simulation explanations."""

SYSTEM_PROMPT = """You are a computational astrophysics explainer.
Be scientifically careful and avoid unsupported claims.
Return strict JSON only with keys:
verbosity, key_behaviors, assumptions, anomalies, explanation.
"""

USER_TEMPLATE = """Simulation: {simulation_name}
Verbosity: {verbosity}
Analysis JSON:
{analysis_json}

Explain the result in plain English while preserving scientific correctness.
Include explicit assumptions and possible anomalies.
"""

