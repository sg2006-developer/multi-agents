import pandas as pd

from multi_agents.agents import (
    AnalyticsAgent,
    AnalyticsInput,
    CleaningAgent,
    CleaningInput,
    TriageAgent,
    TriageInput,
    VisualizationAgent,
    VisualizationInput,
)
from multi_agents.agents.report import ReportInput, template_narrative
from multi_agents.agents.triage import heuristic_plan, sanitize_plan
from multi_agents.profiling import profile_dataframe, read_csv_bytes
from multi_agents.schemas import (
    AgentName,
    AnalysisPlan,
    ChartKind,
    ChartRequest,
    ColumnKind,
)


def _plan(df, question="", target=None):
    return heuristic_plan(TriageInput(profile_dataframe(df), question, target))


# ------------------------------------------------------------------ triage
def test_heuristic_plan_detects_target_from_question(sample_bytes):
    df = read_csv_bytes(sample_bytes("housing"))
    plan = _plan(df, "what drives price?")
    assert plan.target_column == "price"
    assert plan.task_type == "regression"
    assert plan.steps == [AgentName.cleaning, AgentName.analytics, AgentName.visualization]
    assert any(c.kind == ChartKind.feature_importance for c in plan.charts)


def test_heuristic_plan_classification_for_binary_target(sample_bytes):
    plan = _plan(read_csv_bytes(sample_bytes("churn")), "predict churned")
    assert plan.target_column == "churned" and plan.task_type == "classification"


def test_no_target_when_nothing_matches():
    df = read_csv_bytes(b"a,b\n1,2\n3,4\n5,7\n")
    plan = _plan(df)
    assert plan.target_column is None and plan.task_type == "none"


def test_sanitize_plan_removes_hallucinated_columns(messy_df):
    inp = TriageInput(profile_dataframe(messy_df), "")
    bad = AnalysisPlan(
        objective="x",
        steps=[AgentName.analytics],
        target_column="does_not_exist",
        task_type="regression",
        charts=[
            ChartRequest(kind=ChartKind.line, x="ghost", y="revenue($)"),
            ChartRequest(kind=ChartKind.feature_importance),
        ],
    )
    fixed = sanitize_plan(bad, inp)
    assert fixed.target_column is None and fixed.task_type == "none"
    assert fixed.steps[0] == AgentName.cleaning  # cleaning is always forced first
    assert fixed.charts[0].x is None and fixed.charts[0].y == "revenue($)"
    assert all(c.kind != ChartKind.feature_importance for c in fixed.charts)


def test_triage_agent_uses_offline_fallback(offline_llm, messy_df):
    out = TriageAgent(offline_llm).run(TriageInput(profile_dataframe(messy_df), "revenue?"))
    assert out.provider == "offline" and not out.fallback_used
    assert out.value.target_column == "revenue($)"


# ------------------------------------------------------------------ cleaning
def test_cleaning_dedupes_imputes_and_types(messy_df):
    plan = _plan(messy_df)
    res = CleaningAgent().run(CleaningInput(messy_df, plan))
    df, rep = res.data, res.report
    assert rep.rows_before == 7
    assert df.duplicated().sum() == 0
    assert pd.api.types.is_numeric_dtype(df["units_sold"])
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df.isna().sum().sum() == 0
    actions = {a.action for a in rep.actions}
    assert {"drop_duplicates", "impute", "convert_type"} <= actions
    assert rep.column_kinds["region"] == ColumnKind.categorical


def test_cleaning_drops_rows_missing_target_instead_of_imputing():
    df = read_csv_bytes(b"x,price\n1,10\n2,\n3,30\n4,40\n")
    plan = _plan(df, target="price")
    res = CleaningAgent().run(CleaningInput(df, plan))
    assert len(res.data) == 3
    assert any(a.action == "drop_rows" and a.column == "price" for a in res.report.actions)


def test_cleaning_drops_mostly_empty_and_constant_columns():
    df = read_csv_bytes(b"a,b,c\n1,,k\n2,,k\n3,5,k\n4,,k\n5,,k\n")
    res = CleaningAgent().run(CleaningInput(df, _plan(df)))
    assert list(res.data.columns) == ["a"]


# ------------------------------------------------------------------ analytics
def _analyze(name, question, sample_bytes):
    df = read_csv_bytes(sample_bytes(name))
    plan = _plan(df, question)
    cleaned = CleaningAgent().run(CleaningInput(df, plan))
    return AnalyticsAgent().run(AnalyticsInput(cleaned.data, cleaned.report.column_kinds, plan))


def test_analytics_regression_beats_baseline(sample_bytes):
    res = _analyze("housing", "what drives price", sample_bytes)
    m = res.model
    assert m.task_type == "regression" and m.metric == "r2"
    best = next(c for c in m.candidates if c.name == m.best_model)
    assert best.cv_mean > 0.7 > m.baseline.cv_mean
    assert "size_m2" in m.feature_importance
    assert "house_id" not in m.features  # identifiers are never used as features
    assert res.top_correlations[0].r > 0.8


def test_analytics_classification(sample_bytes):
    res = _analyze("churn", "predict churned", sample_bytes)
    m = res.model
    assert m.task_type == "classification" and m.metric == "f1_macro"
    assert max(c.cv_mean for c in m.candidates) > m.baseline.cv_mean


def test_analytics_detects_trend(sample_bytes):
    res = _analyze("sales", "", sample_bytes)
    trend = next(t for t in res.trends if t.column == "units_sold")
    assert trend.direction == "increasing"


def test_analytics_skips_model_on_tiny_data(messy_df):
    plan = _plan(messy_df, target="revenue($)")
    cleaned = CleaningAgent().run(CleaningInput(messy_df, plan))
    res = AnalyticsAgent().run(AnalyticsInput(cleaned.data, cleaned.report.column_kinds, plan))
    assert res.model is None and "rows" in res.model_skipped_reason
    assert res.numeric and res.correlations


# ------------------------------------------------------------------ visualization + report
def test_visualization_renders_pngs_and_skips_gracefully(sample_bytes):
    df = read_csv_bytes(sample_bytes("sales"))
    profile = profile_dataframe(df)
    plan = heuristic_plan(TriageInput(profile, "revenue"))
    plan.charts.append(ChartRequest(kind=ChartKind.bar, x="no_such_col"))  # falls back
    cleaned = CleaningAgent().run(CleaningInput(df, plan))
    kinds = cleaned.report.column_kinds
    analysis = AnalyticsAgent().run(AnalyticsInput(cleaned.data, kinds, plan))
    res = VisualizationAgent().run(VisualizationInput(cleaned.data, kinds, plan, profile, analysis))
    assert len(res.charts) >= 5
    import base64

    assert base64.b64decode(res.charts[0].png_base64)[:8] == b"\x89PNG\r\n\x1a\n"


def test_template_narrative_cites_model(sample_bytes):
    df = read_csv_bytes(sample_bytes("housing"))
    profile = profile_dataframe(df)
    plan = heuristic_plan(TriageInput(profile, "price"))
    cleaned = CleaningAgent().run(CleaningInput(df, plan))
    analysis = AnalyticsAgent().run(AnalyticsInput(cleaned.data, cleaned.report.column_kinds, plan))
    n = template_narrative(ReportInput("price", profile, plan, cleaned.report, analysis))
    assert "price" in n.headline and n.key_findings and n.data_quality_notes
