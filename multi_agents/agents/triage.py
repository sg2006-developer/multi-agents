"""Triage agent: reads the dataset profile + user question and plans the pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..llm import LLMOutcome, LLMRequest, ResilientLLM
from ..schemas import (
    AgentName,
    AnalysisPlan,
    ChartKind,
    ChartRequest,
    ColumnKind,
    DatasetProfile,
)
from .base import Agent

TARGET_HINTS = (
    "target",
    "label",
    "class",
    "churn",
    "churned",
    "outcome",
    "price",
    "revenue",
    "sales",
    "profit",
    "income",
    "salary",
    "score",
    "rating",
    "satisfaction",
    "y",
)
SPECIALISTS = [AgentName.cleaning, AgentName.analytics, AgentName.visualization]

SYSTEM_PROMPT = """You are the Triage Agent of a multi-agent data analysis system.
You coordinate three specialists: cleaning (dedupe, fix types, impute missing values),
analytics (descriptive stats, correlations, trend detection, and an automatically chosen
regression or classification model for a target column), and visualization (charts).
Given a dataset profile and the user's question, produce an analysis plan.
Rules: only use column names that appear in the profile. Pick a target_column only if the
question or the data clearly implies something to predict or explain. Choose up to 6 charts
that answer the question. Available chart kinds: missing_values, histogram,
correlation_heatmap, line (x must be a datetime column), scatter, bar (x categorical),
feature_importance."""


@dataclass
class TriageInput:
    profile: DatasetProfile
    question: str
    target_override: str | None = None


def _pick_target(profile: DatasetProfile, question: str) -> str | None:
    candidates = [
        c
        for c in profile.column_profiles
        if c.kind in (ColumnKind.numeric, ColumnKind.categorical, ColumnKind.boolean)
    ]
    q = question.lower()
    # 1) a column the user named after words like "predict"/"drives"/"explain"
    for col in candidates:
        if re.search(
            rf"(predict|forecast|explain|drives?|affects?|target)\W+(the\s+)?"
            rf"{re.escape(col.name.lower())}",
            q,
        ):
            return col.name
    # 2) well-known target-like names
    for hint in TARGET_HINTS:
        for col in candidates:
            name = re.sub(r"[^a-z]", "_", col.name.lower())
            if hint in name.split("_"):
                return col.name
    return None


def heuristic_plan(inp: TriageInput) -> AnalysisPlan:
    profile = inp.profile
    target = inp.target_override or _pick_target(profile, inp.question)
    numeric = profile.names(ColumnKind.numeric)
    categorical = profile.names(ColumnKind.categorical, ColumnKind.boolean)
    dates = profile.names(ColumnKind.datetime)

    task: str = "none"
    if target and (col := profile.get(target)):
        task = (
            "regression"
            if col.kind == ColumnKind.numeric and col.unique > 10
            else ("classification")
        )

    charts: list[ChartRequest] = []
    if any(c.missing for c in profile.column_profiles):
        charts.append(ChartRequest(kind=ChartKind.missing_values))
    if dates and numeric:
        y = target if target in numeric else numeric[0]
        charts.append(ChartRequest(kind=ChartKind.line, x=dates[0], y=y))
    if numeric:
        charts.append(ChartRequest(kind=ChartKind.histogram))
    if len(numeric) >= 2:
        charts.append(ChartRequest(kind=ChartKind.correlation_heatmap))
        charts.append(ChartRequest(kind=ChartKind.scatter))
    if categorical:
        charts.append(ChartRequest(kind=ChartKind.bar, x=categorical[0]))
    if task != "none":
        charts.append(ChartRequest(kind=ChartKind.feature_importance))

    objective = inp.question.strip() or "Explore the dataset and summarise what stands out."
    return AnalysisPlan(
        objective=objective[:300],
        steps=list(SPECIALISTS),
        target_column=target,
        task_type=task,  # type: ignore[arg-type]
        charts=charts[:6] if len(charts) <= 6 else charts[:5] + charts[-1:],
        rationale="Rule-based plan: run all specialists; target chosen from the question or "
        "common target column names."
        if target
        else "Rule-based plan: no obvious target column, so modelling is skipped.",
    )


def sanitize_plan(plan: AnalysisPlan, inp: TriageInput) -> AnalysisPlan:
    """Guardrail: an LLM may invent columns or skip cleaning. Fix that deterministically."""
    profile = inp.profile
    cols = set(profile.names())

    target = inp.target_override or plan.target_column
    if target not in cols:
        target = None
    task = plan.task_type
    if target is None:
        task = "none"
    elif (col := profile.get(target)) is not None:
        task = (
            "regression"
            if col.kind == ColumnKind.numeric and col.unique > 10
            else ("classification")
        )

    steps = [s for s in SPECIALISTS if s in plan.steps] or list(SPECIALISTS)
    if AgentName.cleaning not in steps:  # downstream agents rely on typed, cleaned columns
        steps.insert(0, AgentName.cleaning)

    charts = []
    for ch in plan.charts:
        if ch.x is not None and ch.x not in cols:
            ch = ch.model_copy(update={"x": None})
        if ch.y is not None and ch.y not in cols:
            ch = ch.model_copy(update={"y": None})
        if ch.kind == ChartKind.feature_importance and target is None:
            continue
        charts.append(ch)
    if not charts:
        charts = heuristic_plan(inp).charts

    return plan.model_copy(
        update={"target_column": target, "task_type": task, "steps": steps, "charts": charts[:8]}
    )


class TriageAgent(Agent[TriageInput, LLMOutcome[AnalysisPlan]]):
    name = AgentName.triage

    def __init__(self, llm: ResilientLLM) -> None:
        self.llm = llm

    def run(self, inp: TriageInput) -> LLMOutcome[AnalysisPlan]:
        user = json.dumps(
            {
                "question": inp.question or "(none - general exploration)",
                "forced_target": inp.target_override,
                "profile": inp.profile.model_dump(mode="json"),
            }
        )
        outcome = self.llm.run(
            LLMRequest(
                task="plan",
                system=SYSTEM_PROMPT,
                user=user,
                schema=AnalysisPlan,
                fallback=lambda: heuristic_plan(inp),
            )
        )
        outcome.value = sanitize_plan(outcome.value, inp)
        return outcome
