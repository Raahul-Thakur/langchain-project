"""OpenAI-compatible provider-agnostic LLM client."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging

from openai import OpenAI

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class LLMConfig:
    """LLM connection settings."""

    model: str
    api_key: str | None
    base_url: str | None = None
    timeout_sec: float = 30.0


class OpenAICompatibleLLM:
    """Thin wrapper around OpenAI-compatible chat completion APIs."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout_sec)

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """Generate text completion."""
        response = self._client.chat.completions.create(
            model=self.config.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    def complete_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> dict:
        """Generate JSON response with fallback parsing."""
        response = self._client.chat.completions.create(
            model=self.config.model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            LOGGER.warning("LLM returned non-JSON content, wrapping raw text.")
            return {"raw": content}

