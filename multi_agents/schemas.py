"""Typed handoff contracts between agents.

Every agent consumes and produces one of these Pydantic models. The orchestrator only passes
validated objects along, so a malformed LLM answer or a broken agent is caught at the boundary
instead of three steps later.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class ColumnKind(StrEnum):
    numeric = "numeric"
    categorical = "categorical"
    datetime = "datetime"
    boolean = "boolean"
    text = "text"
    identifier = "identifier"


class AgentName(StrEnum):
    triage = "triage"
    cleaning = "cleaning"
    analytics = "analytics"
    visualization = "visualization"
    report = "report"


class ChartKind(StrEnum):
    missing_values = "missing_values"
    histogram = "histogram"
    correlation_heatmap = "correlation_heatmap"
    line = "line"
    scatter = "scatter"
    bar = "bar"
    feature_importance = "feature_importance"


TaskType = Literal["regression", "classification", "none"]


# ---------------------------------------------------------------- profiling (input to triage)
class ColumnProfile(BaseModel):
    name: str
    kind: ColumnKind
    dtype: str
    missing: int
    missing_pct: float
    unique: int
    sample_values: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    rows: int
    columns: int
    duplicate_rows: int
    column_profiles: list[ColumnProfile]

    def names(self, *kinds: ColumnKind) -> list[str]:
        return [c.name for c in self.column_profiles if not kinds or c.kind in kinds]

    def get(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.column_profiles if c.name == name), None)


# ---------------------------------------------------------------- triage agent output (LLM)
class ChartRequest(BaseModel):
    kind: ChartKind
    x: str | None = None
    y: str | None = None
    title: str | None = None


class AnalysisPlan(BaseModel):
    objective: str = Field(description="One sentence restating what the user wants to learn.")
    steps: list[AgentName] = Field(
        description="Specialist agents to run, in order. Choose from cleaning, analytics, "
        "visualization."
    )
    target_column: str | None = Field(
        default=None, description="Column to model/predict, or null if there is no clear target."
    )
    task_type: TaskType = "none"
    charts: list[ChartRequest] = Field(default_factory=list, max_length=8)
    rationale: str = ""


# ---------------------------------------------------------------- cleaning agent output
class CleaningAction(BaseModel):
    action: str
    column: str | None = None
    detail: str
    affected: int = 0


class CleaningReport(BaseModel):
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    actions: list[CleaningAction] = Field(default_factory=list)
    outliers: dict[str, int] = Field(default_factory=dict)
    column_kinds: dict[str, ColumnKind] = Field(default_factory=dict)


class CleaningResult(BaseModel):
    """Handoff from cleaning -> analytics/visualization. Carries the cleaned frame itself."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    data: pd.DataFrame
    report: CleaningReport


# ---------------------------------------------------------------- analytics agent output
class NumericSummary(BaseModel):
    column: str
    count: int
    mean: float
    std: float
    min: float
    q25: float
    median: float
    q75: float
    max: float
    skew: float


class CategoricalSummary(BaseModel):
    column: str
    unique: int
    top_values: dict[str, int]


class CorrelationPair(BaseModel):
    a: str
    b: str
    r: float


class ModelScore(BaseModel):
    name: str
    cv_mean: float
    cv_std: float


class ModelResult(BaseModel):
    task_type: Literal["regression", "classification"]
    target: str
    features: list[str]
    metric: str
    n_samples: int
    cv_folds: int
    baseline: ModelScore
    candidates: list[ModelScore]
    best_model: str
    feature_importance: dict[str, float]


class TrendResult(BaseModel):
    date_column: str
    column: str
    slope_per_day: float
    r2: float
    direction: Literal["increasing", "decreasing", "flat"]


class AnalysisResult(BaseModel):
    numeric: list[NumericSummary] = Field(default_factory=list)
    categorical: list[CategoricalSummary] = Field(default_factory=list)
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)
    top_correlations: list[CorrelationPair] = Field(default_factory=list)
    model: ModelResult | None = None
    model_skipped_reason: str | None = None
    trends: list[TrendResult] = Field(default_factory=list)


# ---------------------------------------------------------------- visualization agent output
class Chart(BaseModel):
    kind: ChartKind
    title: str
    description: str
    png_base64: str


class VisualizationResult(BaseModel):
    charts: list[Chart] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- report agent output (LLM)
class Narrative(BaseModel):
    headline: str = Field(description="One-sentence takeaway for a non-technical reader.")
    key_findings: list[str] = Field(description="3-6 bullet findings, each citing a number.")
    data_quality_notes: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- orchestration
StepStatus = Literal["ok", "fallback", "failed", "skipped"]


class StepTrace(BaseModel):
    agent: AgentName
    status: StepStatus
    attempts: int = 1
    duration_ms: float = 0.0
    provider: str | None = None
    message: str = ""


class Report(BaseModel):
    report_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_name: str
    question: str
    provider: str
    profile: DatasetProfile
    plan: AnalysisPlan
    cleaning: CleaningReport | None = None
    analysis: AnalysisResult | None = None
    visualization: VisualizationResult | None = None
    narrative: Narrative
    trace: list[StepTrace]
    cleaned_preview: list[dict[str, Any]] = Field(default_factory=list)
