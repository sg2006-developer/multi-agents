import json

from multi_agents.llm import OpenAIProvider, ResilientLLM
from multi_agents.orchestrator import Orchestrator
from multi_agents.profiling import read_csv_bytes
from multi_agents.schemas import AgentName, AnalysisPlan, Narrative


def test_full_pipeline_offline(offline_llm, sample_bytes):
    report = Orchestrator(offline_llm).run(
        read_csv_bytes(sample_bytes("sales")), dataset_name="sales.csv", question="revenue?"
    )
    assert [t.agent for t in report.trace] == [
        AgentName.triage,
        AgentName.cleaning,
        AgentName.analytics,
        AgentName.visualization,
        AgentName.report,
    ]
    assert all(t.status == "ok" for t in report.trace)
    assert report.analysis.model is not None
    assert report.visualization.charts
    assert len(report.cleaned_preview) == 20
    json.loads(report.model_dump_json())  # whole report is serialisable


def test_pipeline_with_mocked_llm_uses_llm_plan(fake_openai, sample_bytes):
    plan = AnalysisPlan(
        objective="Explain price",
        steps=["cleaning", "analytics"],
        target_column="price",
        task_type="regression",
        charts=[],
        rationale="LLM plan",
    )
    narrative = Narrative(headline="Size drives price", key_findings=["r2 high"])
    client = fake_openai([plan.model_dump_json(), narrative.model_dump_json()])
    llm = ResilientLLM(OpenAIProvider(client=client), max_retries=0)
    report = Orchestrator(llm).run(read_csv_bytes(sample_bytes("housing")), question="price")

    assert report.plan.rationale == "LLM plan"
    assert report.narrative.headline == "Size drives price"
    assert report.visualization is None  # LLM chose not to run visualization
    assert {t.provider for t in report.trace if t.provider} == {"openai"}
    # The narrative prompt contains computed numbers, never raw rows.
    user_prompt = client.completions.calls[1]["messages"][1]["content"]
    assert "best_model" in user_prompt and "390200" not in user_prompt


def test_pipeline_survives_llm_outage(fake_openai, sample_bytes):
    client = fake_openai([ConnectionError("no network")] * 4)
    llm = ResilientLLM(OpenAIProvider(client=client), max_retries=1, sleep=lambda s: None)
    report = Orchestrator(llm).run(read_csv_bytes(sample_bytes("churn")), question="churned")
    statuses = {t.agent: t.status for t in report.trace}
    assert statuses[AgentName.triage] == "fallback"
    assert statuses[AgentName.report] == "fallback"
    assert statuses[AgentName.analytics] == "ok"
    assert report.narrative.key_findings


def test_failing_agent_degrades_instead_of_crashing(offline_llm, sample_bytes, monkeypatch):
    orch = Orchestrator(offline_llm)

    def boom(_):
        raise RuntimeError("cleaning exploded")

    monkeypatch.setattr(orch.cleaning, "run", boom)
    report = orch.run(read_csv_bytes(sample_bytes("housing")))
    statuses = {t.agent: t.status for t in report.trace}
    assert statuses[AgentName.cleaning] == "failed"
    assert statuses[AgentName.analytics] == "skipped"
    assert statuses[AgentName.report] == "ok"
