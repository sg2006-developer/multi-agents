from __future__ import annotations

from .base import LLMProvider, LLMRequest, T


class OfflineProvider(LLMProvider):
    """Deterministic provider: returns the rule-based answer every call site supplies.

    Used when no API key is configured, in tests, and in CI. Same input -> same report.
    """

    name = "offline"

    def generate(self, request: LLMRequest[T]) -> T:
        return request.schema.model_validate(request.fallback().model_dump())
