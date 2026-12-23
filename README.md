# Intelligent Multi-Agent Data Analysis System

> Upload a CSV and a team of agents (triage, cleaning, analytics, visualization and report) plans the analysis, cleans the data, fits an automatically chosen model, draws charts and writes a plain-English report.

[![CI](https://github.com/sg2006-developer/multi-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/sg2006-developer/multi-agents/actions/workflows/ci.yml) <!-- enable by moving ci/github-actions-ci.yml to .github/workflows/ci.yml -->
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-f7931e)
![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20offline-6a4ce2)

![Web UI](docs/screenshots/02-result.png)

More screenshots: [upload form](docs/screenshots/01-upload.png) ·
[housing report](docs/screenshots/03-report.png) · [sales report](docs/screenshots/04-sales-report.png)

## Features

- **Five agents with typed handoffs.** Each agent takes and returns a Pydantic model
  (`AnalysisPlan`, `CleaningResult`, `AnalysisResult`, `VisualizationResult`, `Narrative`),
  so a bad handoff fails at the boundary, not three steps later.
- **LLM-planned, code-computed.** GPT-4-class models plan the analysis and write the narrative.
  Every number comes from pandas or scikit-learn, never from the LLM.
- **Adaptive modelling.** The analytics agent looks at the target and picks regression or
  classification. It drops ID columns, one-hot encodes categoricals, sizes the CV folds to the
  data, and keeps the best cross-validated model, compared against a naive baseline.
- **Auditable cleaning.** Null tokens (`null`, `N/A`, `?`), `$1,200`-style numbers, dates,
  booleans, duplicates, empty and constant columns, and median/mode imputation are all handled.
  IQR outliers are flagged. Every change is logged as an action.
- **Charts.** Missing-value bars, histograms, a correlation heatmap, a time series, a scatter
  plot with a trend line, category bars and feature importance. They are drawn with Matplotlib
  in a colour-blind-safe palette.
- **Resilient.** LLM calls retry with exponential backoff and then fall back to a
  deterministic answer. A failing compute agent is recorded in the trace and later steps
  degrade instead of crashing.
- **Runs without an API key.** `LLM_PROVIDER=auto` uses OpenAI when `OPENAI_API_KEY` is set and
  the deterministic offline provider otherwise. Any OpenAI-compatible endpoint (Azure, Ollama,
  vLLM) works through `OPENAI_BASE_URL`.
- **Three ways to use it.** A web UI, a REST API (OpenAPI docs at `/docs`) and a CLI. Reports
  come as self-contained HTML, Markdown or JSON.
- **Production basics.** Run-id-correlated (optionally JSON) logs, upload size and row limits,
  a report cache keyed by content hash, `/health`, a multi-stage Docker image running as non-root,
  and CI.

## Tech stack

| Layer | Tools |
|---|---|
| Agents and orchestration | Python 3.12, Pydantic v2 (typed handoffs), custom orchestrator |
| LLM | OpenAI API (JSON mode and schema validation), offline deterministic provider |
| Data and ML | pandas, NumPy, scikit-learn (Ridge, LogisticRegression, RandomForest, CV) |
| Visualization | Matplotlib (headless `Agg`) |
| Service | FastAPI, Uvicorn, vanilla HTML/JS frontend |
| Tooling | uv, Ruff, pytest, Docker, GitHub Actions |

## Architecture

```mermaid
flowchart LR
    UI[Web UI / CLI / REST client] -->|CSV + question| API[FastAPI]
    API --> SVC[AnalysisService<br/>validation · cache]
    SVC --> ORCH[Orchestrator]
    ORCH --> T[Triage agent]
    ORCH --> C[Cleaning agent]
    ORCH --> A[Analytics agent]
    ORCH --> V[Visualization agent]
    ORCH --> R[Report agent]
    T & R --> LLM[ResilientLLM<br/>retry + fallback]
    LLM --> OAI[OpenAI / compatible]
    LLM --> OFF[Offline provider]
    A --> SK[scikit-learn]
    V --> MPL[Matplotlib]
    ORCH --> REP[(Report<br/>JSON · HTML · MD)]
```

### Data flow and typed handoffs

```mermaid
flowchart LR
    CSV[raw CSV] --> P[profile_dataframe] -->|DatasetProfile| T[Triage]
    T -->|AnalysisPlan<br/>sanitized| C[Cleaning]
    C -->|CleaningResult<br/>df + CleaningReport| A[Analytics]
    A -->|AnalysisResult<br/>stats · corr · trends · model| V[Visualization]
    V -->|VisualizationResult<br/>PNG charts| R[Report]
    C -. CleaningReport .-> R
    A -. AnalysisResult .-> R
    R -->|Narrative| OUT[Report]
```

### Request sequence (with an LLM outage)

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant O as Orchestrator
    participant L as ResilientLLM
    participant G as OpenAI
    U->>API: POST /api/analyze (file, question)
    API->>O: run(df) in threadpool
    O->>L: plan request (schema=AnalysisPlan, fallback=heuristic_plan)
    L->>G: chat.completions (json_object)
    G-->>L: timeout
    L->>G: retry after 0.5 s backoff
    G-->>L: valid JSON
    L-->>O: AnalysisPlan (attempts=2)
    O->>O: sanitize_plan (drop invented columns)
    O->>O: Cleaning → Analytics → Visualization
    O->>L: narrative request (computed results only)
    L-->>O: Narrative (or deterministic fallback)
    O-->>API: Report + trace
    API-->>U: JSON (UI loads /api/reports/{id}/html)
```

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (or Docker)
- Optional: an OpenAI API key. Without one the app runs in deterministic offline mode.

### Local setup

```bash
git clone https://github.com/sg2006-developer/multi-agents.git
cd multi-agents
uv sync                      # creates .venv with pinned deps
cp .env.example .env         # optional: add OPENAI_API_KEY
make dev                     # http://127.0.0.1:8000  (API docs at /docs)
```

CLI:

```bash
uv run multi-agents analyze samples/housing.csv -q "What drives price?" -o report.html
uv run multi-agents analyze my.csv --target churned -o report.json
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` (OpenAI if a key is set, else offline), `openai` or `offline` |
| `OPENAI_API_KEY` | unset | OpenAI key. Never commit it. |
| `OPENAI_MODEL` | `gpt-4o` | Any chat model that supports JSON mode |
| `OPENAI_BASE_URL` | unset | OpenAI-compatible endpoint (Azure, Ollama `http://localhost:11434/v1`, vLLM) |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `LLM_MAX_RETRIES` | `2` | Retries before the deterministic fallback |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |
| `MAX_ROWS` | `200000` | Row limit per dataset |
| `LOG_LEVEL` | `INFO` | Logging level |
| `LOG_JSON` | `false` | JSON logs (on by default in Docker) |

### Run with Docker

```bash
docker compose up --build                        # http://localhost:8000
OPENAI_API_KEY=sk-... docker compose up --build  # with GPT
make docker-smoke                                # build, /health, analyse a sample, stop
```

### Run tests

```bash
make test     # 48 tests; the LLM is always mocked or offline
make lint     # ruff check + format check
```

## Project structure

```
multi_agents/
├── agents/
│   ├── base.py            # Agent[In, Out] interface
│   ├── triage.py          # plans the pipeline (LLM) + heuristic plan + sanitize_plan guardrail
│   ├── cleaning.py        # dedupe, type fixing, imputation, outlier flags
│   ├── analytics.py       # stats, correlations, trends, adaptive model selection
│   ├── visualization.py   # Matplotlib charts → base64 PNG
│   └── report.py          # narrative (LLM) + template fallback
├── llm/
│   ├── base.py            # LLMProvider, LLMRequest, ResilientLLM (retry/backoff/fallback)
│   ├── openai_provider.py # JSON mode + Pydantic validation
│   ├── offline.py         # deterministic provider
│   └── factory.py         # env-driven provider selection
├── schemas.py             # all typed handoff models
├── profiling.py           # safe CSV reading, column-kind inference
├── orchestrator.py        # runs agents, records StepTrace
├── service.py             # size limits, content-hash cache, samples
├── render.py              # HTML / Markdown reports
├── api.py                 # FastAPI app
├── cli.py                 # `multi-agents analyze|serve`
└── web/static/            # single-page UI
samples/                   # sales.csv, housing.csv, churn.csv (synthetic, seeded)
scripts/                   # make_samples.py, docker_smoke.sh
ci/                        # GitHub Actions workflow (move to .github/workflows/ to enable)
tests/                     # unit, orchestration (mocked OpenAI) and API tests
```

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, version, active LLM provider |
| `GET` | `/api/samples` | Bundled sample datasets (name, columns, suggested question) |
| `POST` | `/api/analyze` | Multipart `file` (CSV), optional `question` and `target` → `Report` JSON |
| `POST` | `/api/samples/{name}/analyze` | JSON `{"question": ..., "target": ...}` → `Report` |
| `GET` | `/api/reports/{id}` | Report JSON (kept in an in-memory LRU cache) |
| `GET` | `/api/reports/{id}/html` | Self-contained HTML report with embedded charts |
| `GET` | `/api/reports/{id}/markdown` | Markdown summary |

```bash
curl -F file=@samples/churn.csv -F question="Why do customers churn?" \
     http://localhost:8000/api/analyze | jq '.narrative'
```

Errors: `422` for an empty or unparsable CSV, a file that is too large, too many rows or an
unknown target column. `404` for an unknown sample or report.

## How it works

1. **Profile.** Each column is classified as numeric, categorical, datetime, boolean, text or
   identifier. Values like `$1,200` or `45%` still count as numeric. Missing counts include
   null-like strings.
2. **Triage (LLM).** The model receives the *profile* (never the raw rows) and the question.
   It returns an `AnalysisPlan`: which specialists to run, the target column, the task type
   and the charts. `sanitize_plan` then enforces the rules: unknown columns are removed,
   cleaning always runs first, and the task type is re-derived from the data. In offline mode
   a rule-based planner finds the target from the question ("what drives *price*") or from
   common names (`price`, `revenue`, `churn`, …).
3. **Cleaning.** Deterministic, with each step logged. Rows with a missing *target* are dropped
   rather than imputed, because made-up labels would leak into evaluation.
4. **Analytics.** Descriptive stats, Pearson correlations, a linear trend per numeric column
   over time (slope/day and R²), and the model:
   - numeric target with more than 10 unique values → **regression**: Ridge vs Random Forest,
     scored by R², with a mean-predicting baseline;
   - otherwise → **classification**: Logistic Regression vs Random Forest, scored by macro-F1,
     with a most-frequent baseline and stratified folds (`k = min(5, smallest class)`).
   The best model by CV mean is refit and its feature importances are reported (|coef| on
   standardised inputs for linear models).
5. **Visualization.** Renders the planned charts. If a chart can't be drawn (for example no
   date column), it is recorded as skipped and the rest still render.
6. **Report (LLM).** The model sees only the computed results and is told to cite only those
   numbers. The offline template produces the same structure.

### Results on the bundled samples (offline mode, measured)

The sample datasets are **synthetic** and generated with a fixed seed by
`scripts/make_samples.py`, so these numbers show the pipeline works. They are not real-world
benchmarks.

| Dataset | Rows | Task (auto) | Best model | CV score | Baseline |
|---|---|---|---|---|---|
| housing.csv | 300 | regression → `price` | Ridge | R² 0.911 | −0.050 |
| sales.csv | 123 (120 after dedupe) | regression → `revenue` | Ridge | R² 0.947 | −0.057 |
| churn.csv | 400 | classification → `churned` | Logistic regression | macro-F1 0.712 | 0.346 |

A full offline run takes about 1.5 s per dataset, mostly CV and chart rendering.

## Deployment

The image is a self-contained web service that listens on `$PORT` (default 8000) and exposes
`/health` for health checks.

- **Render / Railway / Fly.io:** deploy from the Dockerfile and set `PORT` if the platform
  requires it. Add `OPENAI_API_KEY` as a secret, or leave it unset for offline mode.
- **EC2 / any VM:** `docker compose up -d` behind Nginx or Caddy for TLS.
- Reports live in memory, so run a single instance or move the cache to Redis or S3 before
  scaling out.

## Limitations

- Reports are kept in memory (an LRU of 32) and are lost on restart.
- Analysis runs synchronously inside the request. Very large files would need a job queue.
- Models are compared with default hyperparameters (no tuning). Datetime columns are not
  used as model features.
- The offline narrative is a template. It is accurate but less fluent than GPT output.
- Correlation is Pearson only, so non-linear relationships show up only through the
  Random Forest importances.

## Future work

- Background jobs (RQ or Celery) with progress streaming over SSE for each agent step
- Persistent report storage and shareable links
- Hyperparameter search, time-series forecasting, and SHAP explanations
- An LLM "follow-up question" agent that reuses the cached analysis
- Evaluation harness comparing LLM plans against the heuristic plans

## Project history

v0 (December 2024) was a script-based prototype. A GPT-4 triaging agent sent tool calls to
processing, analysis and visualization agents, and the raw data travelled inside the tool
arguments. Several tools were stubs. This version keeps that agent design and rebuilds it
around typed handoffs, deterministic computation, an offline mode, an API and UI, tests and
deployment.
