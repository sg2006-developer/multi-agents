"""Orchestrator: runs the agents in order, passing typed handoffs and recording a trace.

    raw CSV -> profile -> Triage (LLM) -> Cleaning -> Analytics -> Visualization -> Report (LLM)

Failure policy
* LLM steps retry with backoff and then fall back to the deterministic answer (status
  "fallback"), so a flaky or missing API never breaks the run.
* Compute steps are deterministic, so retrying them would just fail again; instead a failure
  is recorded (status "failed") and later steps degrade (e.g. no charts) rather than crash.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import TypeVar

import pandas as pd

from .agents import (
    AnalyticsAgent,
    AnalyticsInput,
    CleaningAgent,
    CleaningInput,
    ReportAgent,
    ReportInput,
    TriageAgent,
    TriageInput,
    VisualizationAgent,
    VisualizationInput,
)
from .llm import LLMOutcome, ResilientLLM
from .logging_setup import run_id_var
from .profiling import profile_dataframe
from .schemas import (
    AgentName,
    AnalysisResult,
    CleaningResult,
    Report,
    StepTrace,
    VisualizationResult,
)

log = logging.getLogger("multi_agents.orchestrator")
T = TypeVar("T")


class Orchestrator:
    def __init__(self, llm: ResilientLLM) -> None:
        self.llm = llm
        self.triage = TriageAgent(llm)
        self.cleaning = CleaningAgent()
        self.analytics = AnalyticsAgent()
        self.visualization = VisualizationAgent()
        self.reporter = ReportAgent(llm)

    # ------------------------------------------------------------------ step runners
    def _llm_step(
        self, agent: AgentName, fn: Callable[[], LLMOutcome[T]], trace: list[StepTrace]
    ) -> T:
        start = time.perf_counter()
        outcome = fn()
        status = "fallback" if outcome.fallback_used else "ok"
        msg = (
            f"provider error, used deterministic fallback: {outcome.error}"
            if outcome.fallback_used
            else ""
        )
        trace.append(
            StepTrace(
                agent=agent,
                status=status,
                attempts=outcome.attempts,
                duration_ms=round((time.perf_counter() - start) * 1000, 1),
                provider=outcome.provider,
                message=msg[:300],
            )
        )
        log.info(
            "step=%s status=%s provider=%s attempts=%d",
            agent,
            status,
            outcome.provider,
            outcome.attempts,
        )
        return outcome.value

    def _compute_step(
        self,
        agent: AgentName,
        fn: Callable[[], T],
        trace: list[StepTrace],
        summary: Callable[[T], str],
    ) -> T | None:
        start = time.perf_counter()
        try:
            value = fn()
        except Exception as exc:
            log.exception("step=%s failed", agent)
            trace.append(
                StepTrace(
                    agent=agent,
                    status="failed",
                    duration_ms=round((time.perf_counter() - start) * 1000, 1),
                    message=f"{type(exc).__name__}: {exc}"[:300],
                )
            )
            return None
        trace.append(
            StepTrace(
                agent=agent,
                status="ok",
                duration_ms=round((time.perf_counter() - start) * 1000, 1),
                message=summary(value),
            )
        )
        log.info("step=%s status=ok", agent)
        return value

    # ------------------------------------------------------------------ pipeline
    def run(
        self,
        df: pd.DataFrame,
        *,
        dataset_name: str = "dataset.csv",
        question: str = "",
        target: str | None = None,
    ) -> Report:
        report_id = uuid.uuid4().hex[:12]
        token = run_id_var.set(report_id)
        try:
            return self._run(report_id, df, dataset_name, question, target)
        finally:
            run_id_var.reset(token)

    def _run(
        self, report_id: str, df: pd.DataFrame, dataset_name: str, question: str, target: str | None
    ) -> Report:
        log.info("run start dataset=%s rows=%d cols=%d", dataset_name, *df.shape)
        trace: list[StepTrace] = []
        profile = profile_dataframe(df)

        plan = self._llm_step(
            AgentName.triage,
            lambda: self.triage.run(TriageInput(profile, question, target or None)),
            trace,
        )

        cleaned: CleaningResult | None = None
        if AgentName.cleaning in plan.steps:
            cleaned = self._compute_step(
                AgentName.cleaning,
                lambda: self.cleaning.run(CleaningInput(df, plan)),
                trace,
                lambda r: (
                    f"{r.report.rows_before}->{r.report.rows_after} rows, "
                    f"{len(r.report.actions)} actions"
                ),
            )

        analysis: AnalysisResult | None = None
        visuals: VisualizationResult | None = None
        if cleaned is None:
            for agent in (AgentName.analytics, AgentName.visualization):
                trace.append(
                    StepTrace(
                        agent=agent, status="skipped", message="cleaning did not produce typed data"
                    )
                )
        else:
            data, kinds = cleaned.data, cleaned.report.column_kinds
            if AgentName.analytics in plan.steps:
                analysis = self._compute_step(
                    AgentName.analytics,
                    lambda: self.analytics.run(AnalyticsInput(data, kinds, plan)),
                    trace,
                    lambda r: (
                        f"model: {r.model.best_model}"
                        if r.model
                        else (r.model_skipped_reason or "stats only")
                    ),
                )
            if AgentName.visualization in plan.steps:
                visuals = self._compute_step(
                    AgentName.visualization,
                    lambda: self.visualization.run(
                        VisualizationInput(data, kinds, plan, profile, analysis)
                    ),
                    trace,
                    lambda r: f"{len(r.charts)} charts, {len(r.skipped)} skipped",
                )

        narrative = self._llm_step(
            AgentName.report,
            lambda: self.reporter.run(
                ReportInput(question, profile, plan, cleaned.report if cleaned else None, analysis)
            ),
            trace,
        )

        preview = []
        if cleaned is not None:
            preview = json.loads(cleaned.data.head(20).to_json(orient="records", date_format="iso"))
        log.info("run done steps=%s", [(t.agent.value, t.status) for t in trace])
        return Report(
            report_id=report_id,
            dataset_name=dataset_name,
            question=question,
            provider=self.llm.name,
            profile=profile,
            plan=plan,
            cleaning=cleaned.report if cleaned else None,
            analysis=analysis,
            visualization=visuals,
            narrative=narrative,
            trace=trace,
            cleaned_preview=preview,
        )
