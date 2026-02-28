"""Provider-agnostic OpenAI-compatible chat client."""

from __future__ import annotations

import json
import logging
from typing import Any

import requests

from app.config import LLMConfig

logger = logging.getLogger(__name__)


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible client for chat completions."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text using configured provider, with safe local fallback."""

        if not self.config.api_key:
            logger.warning("LLM_API_KEY not set; using deterministic fallback response.")
            return json.dumps(
                {
                    "fallback": True,
                    "text": "LLM unavailable. Returned deterministic local explanation based on metrics.",
                }
            )

        url = self.config.api_base.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        }
        response = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout_seconds)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

