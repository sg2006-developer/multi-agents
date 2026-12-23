from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from .base import LLMError, LLMProvider, LLMRequest, T

JSON_INSTRUCTIONS = (
    "\n\nRespond with ONE JSON object and nothing else. It must validate against this JSON "
    "Schema:\n{schema}"
)


class OpenAIProvider(LLMProvider):
    """OpenAI (or any OpenAI-compatible endpoint) using JSON mode + Pydantic validation.

    JSON mode is used rather than strict Structured Outputs so the same code works with
    OpenAI-compatible servers (Azure, Ollama, vLLM) that only support `json_object`.
    Pydantic validation is the real contract; a schema mismatch raises LLMError and is retried.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        if client is None:
            from openai import OpenAI

            # Retries are handled by ResilientLLM so every failure is logged and counted.
            client = OpenAI(
                api_key=api_key, base_url=base_url or None, timeout=timeout, max_retries=0
            )
        self.client = client

    def generate(self, request: LLMRequest[T]) -> T:
        schema = json.dumps(request.schema.model_json_schema())
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": request.system + JSON_INSTRUCTIONS.format(schema=schema),
                    },
                    {"role": "user", "content": request.user},
                ],
            )
        except Exception as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        content = response.choices[0].message.content or ""
        try:
            return request.schema.model_validate_json(content)
        except ValidationError as exc:
            raise LLMError(f"Response did not match {request.schema.__name__}: {exc}") from exc
