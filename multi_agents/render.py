"""Render a Report as a self-contained HTML page (charts embedded) or Markdown."""

from __future__ import annotations

from html import escape

from .schemas import Report

CSS = """
:root{--text:#191919;--muted:#666;--line:#e6e6e6;--accent:#257de0;--bg:#fff;--soft:#f6f7f9}
*{box-sizing:border-box}body{font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
color:var(--text);background:var(--bg);margin:0}main{max-width:1000px;margin:0 auto;padding:28px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px;padding-top:8px;
border-top:1px solid var(--line)}.muted{color:var(--muted)}.headline{font-size:19px;
font-weight:600;background:var(--soft);border-left:4px solid var(--accent);padding:14px 16px;
border-radius:6px;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:13px;
margin:8px 0}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
figure{margin:0;border:1px solid var(--line);border-radius:8px;padding:12px}
figure img{width:100%;height:auto}figcaption{font-size:13px;color:var(--muted);margin-top:6px}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}
.ok{background:#e3f3e6;color:#11622a}.fallback{background:#fff1d6;color:#7a4b00}
.failed{background:#fde2e2;color:#a01b1b}.skipped{background:#eee;color:#555}
.scroll{overflow-x:auto}.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
.kpi{background:var(--soft);border-radius:8px;padding:10px 14px;min-width:130px}
.kpi b{display:block;font-size:20px}
"""


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}"
    return escape(str(v))


def _table(headers: list[str], rows: list[list], numeric_from: int = 1) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{"num" if i >= numeric_from and isinstance(c, int | float) else ""}">'
            f"{_fmt(c)}</td>"
            for i, c in enumerate(r)
        )
        + "</tr>"
        for r in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody>'
        f"</table></div>"
    )


def _ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>" if items else ""


def render_html(r: Report) -> str:
    n, p = r.narrative, r.profile
    parts = [
        f"<h1>Analysis report: {escape(r.dataset_name)}</h1>",
        f'<div class="muted">Report {r.report_id} · {r.created_at:%Y-%m-%d %H:%M UTC} · '
        f"LLM provider: {escape(r.provider)}</div>",
        f'<div class="headline">{escape(n.headline)}</div>',
    ]
    if r.question:
        parts.append(f'<p><span class="muted">Question:</span> {escape(r.question)}</p>')
    rows_after = r.cleaning.rows_after if r.cleaning else p.rows
    kpis = [
        ("Rows (raw)", p.rows),
        ("Rows (clean)", rows_after),
        ("Columns", p.columns),
        ("Charts", len(r.visualization.charts) if r.visualization else 0),
    ]
    if r.analysis and r.analysis.model:
        m = r.analysis.model
        best = next(c for c in m.candidates if c.name == m.best_model)
        kpis.append((f"CV {m.metric}", f"{best.cv_mean:.3f}"))
    parts.append(
        '<div class="kpis">'
        + "".join(
            f'<div class="kpi"><span class="muted">{escape(k)}</span><b>{_fmt(v)}</b></div>'
            for k, v in kpis
        )
        + "</div>"
    )

    parts += ["<h2>Key findings</h2>", _ul(n.key_findings)]
    if n.recommendations:
        parts += ["<h2>Recommendations</h2>", _ul(n.recommendations)]

    if r.visualization and r.visualization.charts:
        parts.append('<h2>Charts</h2><div class="grid">')
        for c in r.visualization.charts:
            parts.append(
                f'<figure><img alt="{escape(c.title)}" '
                f'src="data:image/png;base64,{c.png_base64}">'
                f"<figcaption>{escape(c.description)}</figcaption></figure>"
            )
        parts.append("</div>")

    a = r.analysis
    if a and a.model:
        m = a.model
        parts.append(f"<h2>Model: predicting {escape(m.target)} ({m.task_type})</h2>")
        parts.append(
            f'<p class="muted">{m.n_samples} rows, {len(m.features)} features, '
            f"{m.cv_folds}-fold cross-validation, metric: {m.metric}. "
            f"Best: <b>{escape(m.best_model)}</b>.</p>"
        )
        parts.append(
            _table(
                ["Model", f"CV {m.metric} (mean)", "Std"],
                [[s.name, s.cv_mean, s.cv_std] for s in [m.baseline, *m.candidates]],
            )
        )
    elif a and a.model_skipped_reason:
        parts.append(f'<h2>Model</h2><p class="muted">{escape(a.model_skipped_reason)}</p>')
    if a and a.numeric:
        parts.append("<h2>Descriptive statistics</h2>")
        parts.append(
            _table(
                ["Column", "Count", "Mean", "Std", "Min", "Median", "Max", "Skew"],
                [
                    [s.column, s.count, s.mean, s.std, s.min, s.median, s.max, s.skew]
                    for s in a.numeric
                ],
            )
        )
    if a and a.top_correlations:
        parts.append("<h2>Strongest correlations</h2>")
        parts.append(
            _table(
                ["Column A", "Column B", "Pearson r"],
                [[c.a, c.b, c.r] for c in a.top_correlations],
                numeric_from=2,
            )
        )
    if a and a.trends:
        parts.append("<h2>Trends over time</h2>")
        parts.append(
            _table(
                ["Column", "Slope / day", "R²", "Direction"],
                [[t.column, t.slope_per_day, t.r2, t.direction] for t in a.trends],
            )
        )

    parts += ["<h2>Data quality</h2>", _ul(n.data_quality_notes)]
    if r.cleaning and r.cleaning.actions:
        parts.append(
            _table(
                ["Action", "Column", "Detail", "Affected"],
                [[x.action, x.column or "-", x.detail, x.affected] for x in r.cleaning.actions],
                numeric_from=3,
            )
        )

    parts.append("<h2>Agent trace</h2>")
    parts.append(f'<p class="muted">Plan: {escape(r.plan.rationale)}</p>')
    trace_rows = "".join(
        f"<tr><td>{t.agent.value}</td><td><span class='pill {t.status}'>{t.status}</span></td>"
        f"<td>{escape(t.provider or '-')}</td><td class='num'>{t.attempts}</td>"
        f"<td class='num'>{t.duration_ms:,.0f}</td><td>{escape(t.message)}</td></tr>"
        for t in r.trace
    )
    parts.append(
        "<div class='scroll'><table><thead><tr><th>Agent</th><th>Status</th>"
        "<th>Provider</th><th>Attempts</th><th>ms</th><th>Notes</th></tr></thead>"
        f"<tbody>{trace_rows}</tbody></table></div>"
    )

    body = "\n".join(parts)
    return (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Report: {escape(r.dataset_name)}</title><style>{CSS}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )


def render_markdown(r: Report) -> str:
    n = r.narrative
    lines = [f"# Analysis report: {r.dataset_name}", "", f"**{n.headline}**", ""]
    if r.question:
        lines += [f"_Question:_ {r.question}", ""]
    lines += ["## Key findings", *[f"- {f}" for f in n.key_findings], ""]
    if n.recommendations:
        lines += ["## Recommendations", *[f"- {f}" for f in n.recommendations], ""]
    lines += ["## Data quality", *[f"- {f}" for f in n.data_quality_notes], ""]
    lines += [
        "## Agent trace",
        "",
        "| Agent | Status | Provider | Attempts | ms |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {t.agent.value} | {t.status} | {t.provider or '-'} | {t.attempts} | "
        f"{t.duration_ms:.0f} |"
        for t in r.trace
    ]
    return "\n".join(lines) + "\n"
