from __future__ import annotations

import os
from pathlib import Path

import pytest

# Tests must never hit a real LLM, even if a developer has a key exported.
os.environ["LLM_PROVIDER"] = "offline"
os.environ.pop("OPENAI_API_KEY", None)

from multi_agents.llm import OfflineProvider, ResilientLLM  # noqa: E402
from multi_agents.profiling import read_csv_bytes  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

MESSY_CSV = b"""date, units_sold, revenue($), customer_satisfaction, region
2024-01-01, 100, 5000, 4.5, North
2024-01-02, 150, 7500, 4.8, South
2024-01-03, 120, 6000, 4.6, North
2024-01-01, 100, 5000, 4.5, North
2024-01-04, 200, 10000, 4.9, N/A
2024-01-05, 180, 9000, 4.7, South
2024-01-06, null, 8500, 4.8, North
"""


@pytest.fixture
def offline_llm() -> ResilientLLM:
    return ResilientLLM(OfflineProvider(), max_retries=0)


@pytest.fixture
def messy_df():
    return read_csv_bytes(MESSY_CSV)


@pytest.fixture
def sample_bytes():
    return lambda name: (SAMPLES / f"{name}.csv").read_bytes()


class FakeCompletions:
    """Stand-in for `client.chat.completions` returning queued responses or raising."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out

        class _Msg:
            content = out

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


class FakeOpenAIClient:
    def __init__(self, outputs):
        self.completions = FakeCompletions(outputs)

        class _Chat:
            pass

        self.chat = _Chat()
        self.chat.completions = self.completions


@pytest.fixture
def fake_openai():
    return FakeOpenAIClient
