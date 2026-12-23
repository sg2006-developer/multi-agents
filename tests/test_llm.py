import json

import pytest

from multi_agents.config import Settings
from multi_agents.llm import (
    LLMError,
    LLMRequest,
    OfflineProvider,
    OpenAIProvider,
    ResilientLLM,
    build_llm,
)
from multi_agents.schemas import Narrative

GOOD = Narrative(headline="h", key_findings=["k"])
FALLBACK = Narrative(headline="fallback", key_findings=["deterministic"])


def _req():
    return LLMRequest(
        task="narrative", system="sys", user="{}", schema=Narrative, fallback=lambda: FALLBACK
    )


def test_openai_provider_parses_valid_json(fake_openai):
    client = fake_openai([GOOD.model_dump_json()])
    out = OpenAIProvider(model="gpt-4o", client=client).generate(_req())
    assert out == GOOD
    call = client.completions.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0
    assert "JSON Schema" in call["messages"][0]["content"]


def test_openai_provider_rejects_schema_mismatch(fake_openai):
    client = fake_openai([json.dumps({"headline": 3})])
    with pytest.raises(LLMError, match="did not match"):
        OpenAIProvider(client=client).generate(_req())


def test_resilient_llm_retries_then_succeeds(fake_openai):
    sleeps = []
    client = fake_openai([TimeoutError("slow"), "not json", GOOD.model_dump_json()])
    llm = ResilientLLM(
        OpenAIProvider(client=client), max_retries=2, backoff_seconds=0.1, sleep=sleeps.append
    )
    out = llm.run(_req())
    assert out.value == GOOD and out.attempts == 3 and not out.fallback_used
    assert sleeps == [0.1, 0.2]  # exponential backoff


def test_resilient_llm_falls_back_after_exhausting_retries(fake_openai):
    client = fake_openai([RuntimeError("down")] * 3)
    llm = ResilientLLM(OpenAIProvider(client=client), max_retries=2, sleep=lambda s: None)
    out = llm.run(_req())
    assert out.fallback_used and out.value == FALLBACK and out.provider == "offline"
    assert "down" in out.error


def test_offline_provider_is_deterministic():
    assert OfflineProvider().generate(_req()) == FALLBACK


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"llm_provider": "auto"}, "offline"),
        ({"llm_provider": "auto", "openai_api_key": "sk-test"}, "openai"),
        ({"llm_provider": "offline", "openai_api_key": "sk-test"}, "offline"),
        ({"llm_provider": "openai"}, "offline"),
    ],  # misconfigured -> degrade, don't crash
)
def test_build_llm_selects_provider(env, expected):
    settings = Settings(_env_file=None, **env)
    assert build_llm(settings).name == expected
