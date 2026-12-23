"""Provider-agnostic LLM interface with retries and a deterministic fallback.

Every LLM call in the system is a *structured* request: the caller names a Pydantic schema and
supplies a `fallback` callable that computes a deterministic answer. That contract gives us:

* an offline mode that runs with no API key (the offline provider just calls `fallback`), and
* graceful degradation: if the real provider keeps failing, we still return a valid object.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("multi_agents.llm")


class LLMError(RuntimeError):
    """The provider failed or returned something that does not match the schema."""


@dataclass
class LLMRequest(Generic[T]):
    task: str
    system: str
    user: str
    schema: type[T]
    fallback: Callable[[], T]


@dataclass
class LLMOutcome(Generic[T]):
    value: T
    provider: str
    attempts: int
    fallback_used: bool = False
    error: str | None = None


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, request: LLMRequest[T]) -> T:
        """Return an instance of `request.schema` or raise LLMError."""


class ResilientLLM:
    """Wraps a provider with bounded retries (exponential backoff) and a fallback."""

    def __init__(
        self,
        provider: LLMProvider,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep

    @property
    def name(self) -> str:
        return self.provider.name

    def run(self, request: LLMRequest[T]) -> LLMOutcome[T]:
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            try:
                value = self.provider.generate(request)
                return LLMOutcome(value=value, provider=self.provider.name, attempts=attempts)
            except Exception as exc:  # noqa: BLE001 - any provider failure is retryable once
                last_error = exc
                log.warning(
                    "llm task=%s provider=%s attempt=%d failed: %s",
                    request.task,
                    self.provider.name,
                    attempts,
                    exc,
                )
                if attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (2**attempt))

        log.error("llm task=%s exhausted retries, using deterministic fallback", request.task)
        return LLMOutcome(
            value=request.fallback(),
            provider="offline",
            attempts=attempts,
            fallback_used=True,
            error=str(last_error),
        )
