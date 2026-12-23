from __future__ import annotations

import logging

from ..config import Settings
from .base import ResilientLLM
from .offline import OfflineProvider
from .openai_provider import OpenAIProvider

log = logging.getLogger("multi_agents.llm")


def build_llm(settings: Settings) -> ResilientLLM:
    provider_name = settings.resolved_provider
    if provider_name == "openai":
        if not settings.openai_api_key and not settings.openai_base_url:
            log.warning("LLM_PROVIDER=openai but OPENAI_API_KEY is unset; using offline provider")
            provider = OfflineProvider()
        else:
            provider = OpenAIProvider(
                model=settings.openai_model,
                api_key=settings.openai_api_key or "not-needed",
                base_url=settings.openai_base_url,
                timeout=settings.llm_timeout_seconds,
            )
    else:
        provider = OfflineProvider()
    log.info("LLM provider: %s", provider.name)
    return ResilientLLM(provider, max_retries=settings.llm_max_retries)
