"""Provider-agnostic OpenAI-compatible chat client."""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper around an OpenAI-compatible API with safe fallback mode."""

    def __init__(self, api_base: str, api_key: str | None, model: str) -> None:
        self.model = model
        self._enabled = bool(api_key)
        self._client = OpenAI(api_key=api_key, base_url=api_base) if self._enabled else None

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        if not self._enabled or self._client is None:
            logger.warning("LLM disabled (missing API key). Falling back to deterministic template output.")
            # Fallback output intentionally returns valid JSON-like structure for downstream parsing.
            return json.dumps(
                {
                    "case_summary": "LLM unavailable; generated deterministic summary from model outputs.",
                    "key_risk_signals": ["High model risk score", "Behavioral or location anomaly"],
                    "recommended_action": "review",
                    "confidence": 0.55,
                    "missing_information_checklist": [
                        "Confirm user possession of payment instrument",
                        "Check recent account recovery events",
                    ],
                }
            )

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def extract_json(text: str) -> dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.replace("json", "", 1).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start : end + 1])
            raise
