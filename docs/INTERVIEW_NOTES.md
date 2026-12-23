# Interview notes: Multi-Agent Data Analysis System

## 30-second pitch

"I built a multi-agent data analyst. You upload a CSV and five agents work in sequence. A
triage agent uses GPT-4 to plan the analysis. Cleaning, analytics and visualization agents do
the actual work with pandas, scikit-learn and Matplotlib. A report agent explains the results
in plain English. The agents pass typed Pydantic objects to each other. The LLM only plans and
explains; it never computes numbers, so results are reproducible and nothing is made up. The
analytics agent decides by itself between regression and classification and picks the best
cross-validated model against a baseline. It has a FastAPI backend, a web UI, retries with a
deterministic fallback so it works without an API key, 48 tests with the LLM mocked, Docker
and CI."

## Architecture walkthrough

1. `POST /api/analyze` → `AnalysisService` checks the size limit and the content-hash cache,
   then parses the CSV safely (delimiter sniffing, encoding fallback, row cap).
2. `Orchestrator.run` sets a run id (for logs) and runs these steps:
   - **profile** → `DatasetProfile` (column kinds, missing values, samples)
   - **Triage** (LLM) → `AnalysisPlan`, then `sanitize_plan` guardrails
   - **Cleaning** → `CleaningResult` (DataFrame and an audit log)
   - **Analytics** → `AnalysisResult` (stats, correlations, trends, `ModelResult`)
   - **Visualization** → `VisualizationResult` (base64 PNGs)
   - **Report** (LLM) → `Narrative`
3. Each step appends a `StepTrace` (status, attempts, provider, ms), which the UI shows as the
   pipeline bar.
4. `ResilientLLM` wraps the provider: up to N retries with exponential backoff, then the
   request's `fallback()`.

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| The LLM plans and explains; code computes | No made-up statistics; reproducible; cheaper (the LLM sees the profile and results, not every row) | Less "creative" analysis than letting the LLM write pandas code |
| Pydantic schemas at every handoff | Catches malformed LLM output and agent bugs at the boundary; self-documenting | More boilerplate than passing dicts |
| JSON mode + Pydantic instead of strict Structured Outputs | Works with any OpenAI-compatible server (Ollama, vLLM, Azure) | Schema adherence is checked after the call, so a mismatch costs a retry |
| Every LLM call carries a deterministic `fallback` | Offline mode for free; graceful degradation during outages; deterministic CI | Two code paths to maintain (prompt and heuristic) |
| `sanitize_plan` guardrail | The LLM can invent columns or skip cleaning; fix it deterministically instead of trusting it | Limits the LLM's freedom to some extent |
| No retries for compute agents | They are deterministic, so a retry fails the same way; mark the step failed and degrade | A transient error (rare here) is not retried |
| Drop rows with a missing target instead of imputing | Imputed labels would inflate CV scores | Fewer training rows |
| CV against a dummy baseline | "R² 0.9" means nothing without a reference; a negative-R² baseline shows real lift | Slightly more compute |
| Content-hash cache | Re-submitting the same file doesn't re-pay for LLM calls | In-memory only, single instance |
| `run_in_threadpool` for analysis | pandas, sklearn and Matplotlib are CPU-bound and would block the event loop | Concurrency is bounded by the threadpool; a job queue would scale better |

## Likely questions

**Why multiple agents instead of one big prompt?**
Separation of concerns. Each agent has one job, a small prompt or no LLM at all, and a typed
contract. I can test them in isolation, swap one out (for example add a forecasting agent),
and see exactly which step failed in the trace.

**How do agents communicate?**
Through structured handoffs. Each agent's output is a Pydantic model, and the orchestrator
passes it on as the next agent's input. There is no shared mutable state or free-text chat
between agents. That replaced v0, where raw CSV text was passed inside GPT tool-call arguments.

**How do you stop the LLM from hallucinating?**
Three layers. (1) It never computes numbers. (2) Its outputs must validate against a schema,
or the call is retried. (3) `sanitize_plan` checks the plan against the real columns. The
report prompt says to cite only the provided numbers, and it only receives computed results.

**What does "adaptive statistical modelling" mean here?**
The analytics agent inspects the target. Numeric with more than 10 unique values means
regression (R²); otherwise classification (macro-F1, stratified folds). Folds are sized to the
data (`min(5, rows // 5)` or the smallest class count). ID-like and high-cardinality columns
are excluded, and the agent skips modelling with a stated reason below 20 rows. Two candidates
plus a baseline are cross-validated and the best is kept.

**Why macro-F1 and not accuracy?**
Churn-style targets are imbalanced. Accuracy rewards predicting the majority class. On
churn.csv the most-frequent baseline gets macro-F1 0.346, while the best model gets 0.712.

**What happens if OpenAI is down?**
`ResilientLLM` retries twice with 0.5 s and 1 s backoff, then uses the deterministic fallback.
The trace marks the step `fallback`, so the user still gets a full report. This is covered by
`test_pipeline_survives_llm_outage`.

**How did you test LLM code?**
The OpenAI client is injected. Tests pass a fake client that returns queued JSON or raises
errors. That checks parsing, schema rejection, retry counts, backoff timing, fallback, and that
the report prompt contains computed results and not raw rows. CI forces `LLM_PROVIDER=offline`.

**How would you scale it?**
Move analysis to a job queue with workers and stream per-agent progress over SSE. Store
reports in S3 or Postgres and the cache in Redis. Sample very large files before profiling.

**Why Ridge and Random Forest?**
They are a strong, cheap pair. A linear model is interpretable and wins on linear data (as on
these synthetic samples), and Random Forest captures non-linearity and interactions without
scaling. Both have feature importances, which the report uses.

## Metrics (measured on the synthetic, seeded sample data)

- housing: Ridge R² **0.911** (5-fold CV) vs baseline −0.050
- sales: Ridge R² **0.947** vs −0.057; cleaning removed 3 duplicate rows and imputed 3 columns
- churn: Logistic regression macro-F1 **0.712** vs baseline 0.346
- About 1.5 s per full offline run; 48 tests pass in about 15 s

Be clear in interviews that these datasets are synthetic demos and not real-world results.

## What I'd improve next

- Async job queue with live progress for each agent
- Hyperparameter tuning and SHAP explanations
- Persistent storage, auth and shareable report links
- An eval set comparing LLM plans against the heuristic plans (target choice accuracy)
- A follow-up Q&A agent over the cached `AnalysisResult`
