"""Analytics agent: descriptive statistics, correlations, trends and adaptive modelling.

"Adaptive" means the agent inspects the target and the data size and then decides:
regression vs classification, which features to use, how many CV folds are valid, and which
candidate model wins under cross-validation against a naive baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..schemas import (
    AgentName,
    AnalysisPlan,
    AnalysisResult,
    CategoricalSummary,
    ColumnKind,
    CorrelationPair,
    ModelResult,
    ModelScore,
    NumericSummary,
    TrendResult,
)
from .base import Agent

log = logging.getLogger("multi_agents.agents.analytics")

MIN_ROWS_FOR_MODEL = 20
MAX_CATEGORY_LEVELS = 25
RANDOM_STATE = 42


@dataclass
class AnalyticsInput:
    data: pd.DataFrame
    kinds: dict[str, ColumnKind]
    plan: AnalysisPlan


def _f(x: float) -> float:
    return 0.0 if x is None or not np.isfinite(x) else round(float(x), 6)


class AnalyticsAgent(Agent[AnalyticsInput, AnalysisResult]):
    name = AgentName.analytics

    def run(self, inp: AnalyticsInput) -> AnalysisResult:
        df, kinds = inp.data, inp.kinds
        numeric = [c for c, k in kinds.items() if k == ColumnKind.numeric]
        categorical = [
            c for c, k in kinds.items() if k in (ColumnKind.categorical, ColumnKind.boolean)
        ]
        dates = [c for c, k in kinds.items() if k == ColumnKind.datetime]

        result = AnalysisResult(
            numeric=[self._numeric_summary(df[c]) for c in numeric],
            categorical=[self._categorical_summary(df[c]) for c in categorical],
        )
        if len(numeric) >= 2:
            corr = df[numeric].corr(method="pearson")
            result.correlations = {a: {b: _f(corr.loc[a, b]) for b in numeric} for a in numeric}
            pairs = [
                CorrelationPair(a=a, b=b, r=_f(corr.loc[a, b]))
                for i, a in enumerate(numeric)
                for b in numeric[i + 1 :]
                if np.isfinite(corr.loc[a, b])
            ]
            result.top_correlations = sorted(pairs, key=lambda p: -abs(p.r))[:5]
        if dates:
            result.trends = self._trends(df, dates[0], numeric[:6])

        target = inp.plan.target_column
        if not target or target not in df.columns:
            result.model_skipped_reason = "No target column selected."
        else:
            try:
                result.model, result.model_skipped_reason = self._model(df, kinds, target)
            except Exception as exc:  # modelling is best-effort; stats are still useful
                log.exception("modelling failed")
                result.model_skipped_reason = f"Modelling failed: {exc}"
        return result

    # ------------------------------------------------------------------ statistics
    @staticmethod
    def _numeric_summary(s: pd.Series) -> NumericSummary:
        s = s.dropna().astype(float)
        q = s.quantile([0.25, 0.5, 0.75])
        return NumericSummary(
            column=str(s.name),
            count=int(s.count()),
            mean=_f(s.mean()),
            std=_f(s.std()),
            min=_f(s.min()),
            q25=_f(q[0.25]),
            median=_f(q[0.5]),
            q75=_f(q[0.75]),
            max=_f(s.max()),
            skew=_f(s.skew()) if len(s) > 2 else 0.0,
        )

    @staticmethod
    def _categorical_summary(s: pd.Series) -> CategoricalSummary:
        counts = s.astype(str).value_counts().head(10)
        return CategoricalSummary(
            column=str(s.name),
            unique=int(s.nunique()),
            top_values={str(k): int(v) for k, v in counts.items()},
        )

    @staticmethod
    def _trends(df: pd.DataFrame, date_col: str, cols: list[str]) -> list[TrendResult]:
        sub = df.dropna(subset=[date_col]).sort_values(date_col)
        if len(sub) < 3:
            return []
        days = (sub[date_col] - sub[date_col].min()).dt.total_seconds().to_numpy() / 86400
        if np.ptp(days) == 0:
            return []
        trends = []
        for col in cols:
            y = sub[col].to_numpy(dtype=float)
            slope, intercept = np.polyfit(days, y, 1)
            pred = slope * days + intercept
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1 - float(((y - pred) ** 2).sum()) / ss_tot if ss_tot else 0.0
            direction = "flat" if r2 < 0.1 else ("increasing" if slope > 0 else "decreasing")
            trends.append(
                TrendResult(
                    date_column=date_col,
                    column=col,
                    slope_per_day=_f(slope),
                    r2=_f(r2),
                    direction=direction,
                )
            )
        return trends

    # ------------------------------------------------------------------ modelling
    def _model(self, df: pd.DataFrame, kinds: dict[str, ColumnKind], target: str):
        data = df.dropna(subset=[target])
        if len(data) < MIN_ROWS_FOR_MODEL:
            return None, f"Only {len(data)} rows; need {MIN_ROWS_FOR_MODEL}+ for a reliable model."

        y = data[target]
        is_regression = kinds.get(target) == ColumnKind.numeric and y.nunique() > 10
        num_feats = [c for c, k in kinds.items() if k == ColumnKind.numeric and c != target]
        cat_feats = [
            c
            for c, k in kinds.items()
            if k in (ColumnKind.categorical, ColumnKind.boolean)
            and c != target
            and data[c].nunique() <= MAX_CATEGORY_LEVELS
        ]
        if not num_feats and not cat_feats:
            return None, "No usable feature columns besides the target."

        X = data[num_feats + cat_feats].copy()
        for c in cat_feats:
            X[c] = X[c].astype(str)
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), num_feats),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
            ],
            verbose_feature_names_out=False,
        )

        if is_regression:
            y = y.astype(float)
            metric, scoring = "r2", "r2"
            cv = KFold(n_splits=min(5, len(data) // 5), shuffle=True, random_state=RANDOM_STATE)
            baseline = DummyRegressor(strategy="mean")
            candidates = {
                "Ridge regression": Ridge(alpha=1.0),
                "Random forest": RandomForestRegressor(
                    n_estimators=150, random_state=RANDOM_STATE, n_jobs=1
                ),
            }
        else:
            y = y.astype(str)
            min_class = int(y.value_counts().min())
            if y.nunique() < 2 or min_class < 2:
                return None, "Target needs at least two classes with 2+ rows each."
            metric, scoring = "f1_macro", "f1_macro"
            cv = StratifiedKFold(
                n_splits=min(5, min_class), shuffle=True, random_state=RANDOM_STATE
            )
            baseline = DummyClassifier(strategy="most_frequent")
            candidates = {
                "Logistic regression": LogisticRegression(max_iter=2000),
                "Random forest": RandomForestClassifier(
                    n_estimators=150, random_state=RANDOM_STATE, n_jobs=1
                ),
            }

        def score(estimator) -> tuple[float, float, Pipeline]:
            pipe = Pipeline([("pre", pre), ("model", estimator)])
            scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
            return float(scores.mean()), float(scores.std()), pipe

        base_mean, base_std, _ = score(baseline)
        scored = {name: score(est) for name, est in candidates.items()}
        best_name = max(scored, key=lambda n: scored[n][0])
        best_pipe = scored[best_name][2].fit(X, y)

        names = list(best_pipe.named_steps["pre"].get_feature_names_out())
        model = best_pipe.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            raw = np.asarray(model.feature_importances_)
        else:  # linear model on standardised inputs: |coef| is a fair importance proxy
            raw = np.abs(np.atleast_2d(model.coef_)).mean(axis=0)
        total = raw.sum() or 1.0
        importance = sorted(zip(names, raw / total, strict=True), key=lambda t: -t[1])[:10]

        return ModelResult(
            task_type="regression" if is_regression else "classification",
            target=target,
            features=num_feats + cat_feats,
            metric=metric,
            n_samples=len(data),
            cv_folds=cv.get_n_splits(),
            baseline=ModelScore(
                name="Baseline (" + ("mean" if is_regression else "most frequent") + ")",
                cv_mean=_f(base_mean),
                cv_std=_f(base_std),
            ),
            candidates=[
                ModelScore(name=n, cv_mean=_f(m), cv_std=_f(s)) for n, (m, s, _) in scored.items()
            ],
            best_model=best_name,
            feature_importance={n: round(float(v), 4) for n, v in importance},
        ), None
