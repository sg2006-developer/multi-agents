"""Visualization agent: renders the charts in the plan to PNG (base64) with Matplotlib."""

from __future__ import annotations

import base64
import io
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # headless: no display server in Docker/CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..schemas import (  # noqa: E402
    AgentName,
    AnalysisPlan,
    AnalysisResult,
    Chart,
    ChartKind,
    ChartRequest,
    ColumnKind,
    DatasetProfile,
    VisualizationResult,
)
from .base import Agent  # noqa: E402

log = logging.getLogger("multi_agents.agents.visualization")

# Colour-blind-validated palette (blue / orange) and recessive greys for axes and grid.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f2f2f2", BLUE])

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
    }
)


@dataclass
class VisualizationInput:
    data: pd.DataFrame
    kinds: dict[str, ColumnKind]
    plan: AnalysisPlan
    raw_profile: DatasetProfile
    analysis: AnalysisResult | None = None


class ChartSkipped(Exception):
    pass


def _encode(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


class VisualizationAgent(Agent[VisualizationInput, VisualizationResult]):
    name = AgentName.visualization

    def run(self, inp: VisualizationInput) -> VisualizationResult:
        renderers: dict[ChartKind, Callable[[VisualizationInput, ChartRequest], Chart]] = {
            ChartKind.missing_values: self._missing,
            ChartKind.histogram: self._histogram,
            ChartKind.correlation_heatmap: self._heatmap,
            ChartKind.line: self._line,
            ChartKind.scatter: self._scatter,
            ChartKind.bar: self._bar,
            ChartKind.feature_importance: self._importance,
        }
        result = VisualizationResult()
        seen: set[tuple] = set()
        for req in inp.plan.charts:
            key = (req.kind, req.x, req.y)
            if key in seen:
                continue
            seen.add(key)
            try:
                result.charts.append(renderers[req.kind](inp, req))
            except ChartSkipped as exc:
                result.skipped.append(f"{req.kind.value}: {exc}")
            except Exception as exc:  # one broken chart must not sink the report
                log.exception("chart %s failed", req.kind)
                result.skipped.append(f"{req.kind.value}: error {exc}")
            finally:
                plt.close("all")
        return result

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _cols(inp: VisualizationInput, *kinds: ColumnKind) -> list[str]:
        return [c for c, k in inp.kinds.items() if k in kinds and c in inp.data.columns]

    # ------------------------------------------------------------------ renderers
    def _missing(self, inp, req) -> Chart:
        miss = [(c.name, c.missing_pct) for c in inp.raw_profile.column_profiles if c.missing]
        if not miss:
            raise ChartSkipped("no missing values")
        miss.sort(key=lambda t: t[1])
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(miss) + 1.2))
        bars = ax.barh([m[0] for m in miss], [m[1] for m in miss], color=BLUE, height=0.6)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, color=TEXT)
        ax.set_xlabel("% of rows missing (before cleaning)")
        ax.grid(axis="y", visible=False)
        ax.set_title(req.title or "Missing values by column")
        return Chart(
            kind=req.kind,
            title=req.title or "Missing values by column",
            description="Share of empty or null-like cells per column in the raw upload.",
            png_base64=_encode(fig),
        )

    def _histogram(self, inp, req) -> Chart:
        cols = [req.x] if req.x in inp.data.columns else self._cols(inp, ColumnKind.numeric)[:6]
        cols = [c for c in cols if pd.api.types.is_numeric_dtype(inp.data[c])]
        if not cols:
            raise ChartSkipped("no numeric columns")
        n = len(cols)
        ncols = min(2, n)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), squeeze=False)
        for ax, col in zip(axes.flat, cols, strict=False):
            values = inp.data[col].dropna()
            ax.hist(
                values,
                bins=min(30, max(5, values.nunique())),
                color=BLUE,
                edgecolor="white",
                linewidth=1,
            )
            ax.axvline(values.median(), color=TEXT, linestyle="--", linewidth=1)
            ax.set_title(col, fontsize=10)
            ax.grid(axis="x", visible=False)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        title = req.title or "Distributions of numeric columns"
        fig.suptitle(title, x=0.01, ha="left", fontweight="semibold", color=TEXT)
        fig.tight_layout()
        return Chart(
            kind=req.kind,
            title=title,
            description="Histograms after cleaning; dashed line marks the median.",
            png_base64=_encode(fig),
        )

    def _heatmap(self, inp, req) -> Chart:
        corr = (inp.analysis.correlations if inp.analysis else {}) or {}
        if len(corr) < 2:
            raise ChartSkipped("need 2+ numeric columns")
        names = list(corr)[:12]
        m = np.array([[corr[a][b] for b in names] for a in names])
        size = max(4.5, 0.6 * len(names) + 2)
        fig, ax = plt.subplots(figsize=(size + 1, size))
        im = ax.imshow(m, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.grid(False)
        if len(names) <= 10:
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(
                        j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8, color=TEXT
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
        title = req.title or "Correlation matrix"
        ax.set_title(title)
        return Chart(
            kind=req.kind,
            title=title,
            description="Pearson correlation between numeric columns (-1 to 1).",
            png_base64=_encode(fig),
        )

    def _line(self, inp, req) -> Chart:
        dates = self._cols(inp, ColumnKind.datetime)
        x = req.x if req.x in dates else (dates[0] if dates else None)
        numeric = self._cols(inp, ColumnKind.numeric)
        y = req.y if req.y in numeric else (numeric[0] if numeric else None)
        if x is None or y is None:
            raise ChartSkipped("need a datetime and a numeric column")
        sub = inp.data[[x, y]].dropna().groupby(x, as_index=False)[y].mean().sort_values(x)
        if len(sub) < 2:
            raise ChartSkipped("not enough dated points")
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(sub[x], sub[y], color=BLUE, marker="o" if len(sub) <= 40 else None, markersize=5)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        fig.autofmt_xdate()
        title = req.title or f"{y} over time"
        ax.set_title(title)
        return Chart(
            kind=req.kind,
            title=title,
            description=f"Mean {y} per {x} value.",
            png_base64=_encode(fig),
        )

    def _scatter(self, inp, req) -> Chart:
        numeric = self._cols(inp, ColumnKind.numeric)
        x, y = req.x, req.y
        if x not in numeric or y not in numeric or x == y:
            top = inp.analysis.top_correlations if inp.analysis else []
            if not top or abs(top[0].r) < 0.2:
                raise ChartSkipped("no meaningfully correlated pair (|r| < 0.2)")
            x, y = top[0].a, top[0].b
        sub = inp.data[[x, y]].dropna()
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.scatter(sub[x], sub[y], s=28, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.8)
        if len(sub) >= 3 and sub[x].nunique() > 1:
            slope, intercept = np.polyfit(sub[x], sub[y], 1)
            xs = np.linspace(sub[x].min(), sub[x].max(), 50)
            ax.plot(xs, slope * xs + intercept, color=ORANGE, linestyle="--", label="Linear fit")
            ax.legend(frameon=False)
        r = sub[x].corr(sub[y])
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        title = req.title or f"{y} vs {x} (r = {r:.2f})"
        ax.set_title(title)
        return Chart(
            kind=req.kind,
            title=title,
            description="Strongest correlated pair with a least-squares trend line.",
            png_base64=_encode(fig),
        )

    def _bar(self, inp, req) -> Chart:
        cats = self._cols(inp, ColumnKind.categorical, ColumnKind.boolean)
        x = req.x if req.x in cats else (cats[0] if cats else None)
        if x is None:
            raise ChartSkipped("no categorical column")
        numeric = self._cols(inp, ColumnKind.numeric)
        y = req.y if req.y in numeric else None
        if y:
            series = inp.data.groupby(inp.data[x].astype(str))[y].mean()
            label, desc = f"Mean {y}", f"Average {y} for each {x} (top 12)."
        else:
            series = inp.data[x].astype(str).value_counts()
            label, desc = "Rows", f"Row count for each {x} (top 12)."
        series = series.sort_values(ascending=False).head(12)[::-1]
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(series) + 1.2))
        bars = ax.barh(series.index, series.values, color=BLUE, height=0.6)
        ax.bar_label(bars, fmt="%.4g", padding=3, color=TEXT)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        title = req.title or (f"{label} by {x}")
        ax.set_title(title)
        return Chart(kind=req.kind, title=title, description=desc, png_base64=_encode(fig))

    def _importance(self, inp, req) -> Chart:
        model = inp.analysis.model if inp.analysis else None
        if model is None or not model.feature_importance:
            raise ChartSkipped("no model was trained")
        items = sorted(model.feature_importance.items(), key=lambda t: t[1])
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(items) + 1.2))
        bars = ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.6)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=TEXT)
        ax.set_xlabel("Relative importance")
        ax.grid(axis="y", visible=False)
        title = req.title or f"What drives {model.target} ({model.best_model})"
        ax.set_title(title)
        return Chart(
            kind=req.kind,
            title=title,
            description="Feature importance from the best cross-validated model.",
            png_base64=_encode(fig),
        )
