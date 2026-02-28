"""Prompt templates for simulation-focused physics Q&A."""

SYSTEM_PROMPT = """You are an astrophysics QA assistant.
Answer using computed metrics only. Avoid hallucinations.
Return strict JSON with keys: question, answer, cited_values, reasoning_steps.
"""

USER_TEMPLATE = """Question: {question}
Simulation Name: {simulation_name}
Analysis JSON:
{analysis_json}

Answer clearly and cite computed values in cited_values.
"""

