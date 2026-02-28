"""Provider-agnostic LLM client helpers."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from langchain.chat_models import init_chat_model

LOGGER = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper around LangChain chat model initialization."""

    def __init__(self) -> None:
        self.model = self._build_model()

    def _build_model(self) -> Any:
        provider = os.getenv("LLM_PROVIDER", "openai")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))

        try:
            return init_chat_model(
                model=model,
                model_provider=provider,
                temperature=temperature,
            )
        except Exception as exc:
            LOGGER.warning("Failed to initialize LLM provider=%s model=%s: %s", provider, model, exc)
            return None

    def invoke_json(self, prompt: str) -> dict[str, Any]:
        """Invoke model and parse JSON with defensive fallback."""

        if self.model is None:
            return {}

        try:
            response = self.model.invoke(prompt)
            content = getattr(response, "content", "")
            if isinstance(content, list):
                content = "\n".join(str(item) for item in content)
            return json.loads(str(content))
        except Exception as exc:
            LOGGER.warning("LLM JSON invocation failed: %s", exc)
            return {}

    def invoke_text(self, prompt: str) -> str:
        """Invoke model and return plain text."""

        if self.model is None:
            return ""

        try:
            response = self.model.invoke(prompt)
            return str(getattr(response, "content", ""))
        except Exception as exc:
            LOGGER.warning("LLM text invocation failed: %s", exc)
            return ""
