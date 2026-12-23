"""Report agent: turns the computed results into a plain-English narrative.

The LLM only *explains* numbers that the analytics agent already computed; it never computes
them. That keeps the statistics reproducible and stops the model from inventing figures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..llm import LLMOutcome, LLMRequest, ResilientLLM
from ..schemas import (
    AgentName,
    AnalysisPlan,
    AnalysisResult,
    CleaningReport,
    DatasetProfile,
    Narrative,
)
from .base import Agent

SYSTEM_PROMPT = """You are the Report Agent of a multi-agent data analysis system.
You receive the user's question and results that other agents already computed (cleaning log,
statistics, correlations, trends, model scores). Write a concise narrative for a non-technical
reader. Only cite numbers that appear in the input; never invent values. Mention data quality
issues and whether the model beats its baseline. Keep each bullet under 30 words."""


@dataclass
class ReportInput:
    question: str
    profile: DatasetProfile
    plan: AnalysisPlan
    cleaning: CleaningReport | None
    analysis: AnalysisResult | None


def _strength(r: float) -> str:
    a = abs(r)
    return (
        "very strong"
        if a >= 0.8
        else "strong"
        if a >= 0.6
        else ("moderate" if a >= 0.4 else "weak")
    )


def template_narrative(inp: ReportInput) -> Narrative:
    p, c, a = inp.profile, inp.cleaning, inp.analysis
    findings: list[str] = []
    quality: list[str] = []
    recs: list[str] = []

    if a and a.model:
        m = a.model
        best = next(s for s in m.candidates if s.name == m.best_model)
        lift = best.cv_mean - m.baseline.cv_mean
        top = list(m.feature_importance)[:3]
        findings.append(
            f"{m.best_model} predicts {m.target} with cross-validated {m.metric} = "
            f"{best.cv_mean:.3f} (baseline {m.baseline.cv_mean:.3f}, {m.cv_folds}-fold CV)."
        )
        if top:
            findings.append(f"The most influential features for {m.target} are {', '.join(top)}.")
        if lift <= 0.02:
            recs.append(
                f"The model barely beats the baseline; collect more informative "
                f"features before relying on predictions of {m.target}."
            )
    for pair in a.top_correlations[:2] if a else []:
        if abs(pair.r) >= 0.3:
            sign = "positive" if pair.r > 0 else "negative"
            findings.append(
                f"{pair.a} and {pair.b} have a {_strength(pair.r)} {sign} "
                f"correlation (r = {pair.r:.2f})."
            )
    for t in a.trends if a else []:
        if t.direction != "flat":
            findings.append(
                f"{t.column} is {t.direction} over time "
                f"({t.slope_per_day:+.3g} per day, R² = {t.r2:.2f})."
            )
            break
    if a and a.numeric and len(findings) < 3:
        s = max(a.numeric, key=lambda n: abs(n.skew))
        findings.append(
            f"{s.column} ranges from {s.min:.4g} to {s.max:.4g} "
            f"(median {s.median:.4g}, skew {s.skew:.2f})."
        )
    if a and a.categorical and len(findings) < 4:
        cat = a.categorical[0]
        top_value, count = next(iter(cat.top_values.items()))
        findings.append(f"The most common {cat.column} is '{top_value}' ({count} rows).")

    if c:
        removed = c.rows_before - c.rows_after
        quality.append(
            f"Cleaning kept {c.rows_after} of {c.rows_before} rows "
            f"({removed} removed) and {c.columns_after} of {c.columns_before} columns."
        )
        imputed = [x for x in c.actions if x.action == "impute"]
        if imputed:
            quality.append(
                f"Missing values were imputed in {len(imputed)} column(s): "
                f"{', '.join(x.column or '' for x in imputed[:4])}."
            )
        if c.outliers:
            col, n = max(c.outliers.items(), key=lambda t: t[1])
            quality.append(
                f"{sum(c.outliers.values())} potential outliers flagged (IQR rule); "
                f"most in {col} ({n})."
            )
    if a and a.model_skipped_reason:
        quality.append(f"Modelling skipped: {a.model_skipped_reason}")
        recs.append("Choose a target column to get a predictive model and feature importance.")
    if p.rows < 100:
        recs.append(f"Only {p.rows} rows were provided; results are indicative, not conclusive.")
    if not recs:
        recs.append(
            "Validate the strongest relationships with a held-out dataset before acting on them."
        )

    if a and a.model:
        headline = (
            f"{a.model.best_model} explains {a.model.target} best; top driver: "
            f"{next(iter(a.model.feature_importance), 'n/a')}."
        )
    elif a and a.top_correlations:
        t = a.top_correlations[0]
        headline = f"Strongest relationship: {t.a} vs {t.b} (r = {t.r:.2f})."
    else:
        headline = f"Profiled {p.rows} rows across {p.columns} columns."
    return Narrative(
        headline=headline,
        key_findings=findings[:6] or [headline],
        data_quality_notes=quality,
        recommendations=recs[:4],
    )


class ReportAgent(Agent[ReportInput, LLMOutcome[Narrative]]):
    name = AgentName.report

    def __init__(self, llm: ResilientLLM) -> None:
        self.llm = llm

    def run(self, inp: ReportInput) -> LLMOutcome[Narrative]:
        payload = {
            "question": inp.question,
            "objective": inp.plan.objective,
            "dataset": {"rows": inp.profile.rows, "columns": inp.profile.columns},
            "cleaning": inp.cleaning.model_dump(mode="json") if inp.cleaning else None,
            "analysis": inp.analysis.model_dump(mode="json", exclude={"correlations"})
            if inp.analysis
            else None,
        }
        return self.llm.run(
            LLMRequest(
                task="narrative",
                system=SYSTEM_PROMPT,
                user=json.dumps(payload, default=str),
                schema=Narrative,
                fallback=lambda: template_narrative(inp),
            )
        )
