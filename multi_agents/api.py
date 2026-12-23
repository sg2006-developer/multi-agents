"""FastAPI app: upload a CSV (or pick a sample) and get a report with charts."""

import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .config import get_settings
from .logging_setup import configure_logging
from .profiling import DatasetError
from .render import render_html, render_markdown
from .schemas import Report
from .service import AnalysisService

STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"
log = logging.getLogger("multi_agents.api")


class SampleRequest(BaseModel):
    question: str | None = None
    target: str | None = None


def create_app(service: AnalysisService | None = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(
        title="Multi-Agent Data Analysis API",
        version=__version__,
        description="Triage -> Cleaning -> Analytics -> Visualization -> Report agents.",
    )
    app.state.service = service or AnalysisService(settings)

    def svc() -> AnalysisService:
        return app.state.service

    Svc = Annotated[AnalysisService, Depends(svc)]

    def _get(service: AnalysisService, report_id: str) -> Report:
        report = service.get(report_id)
        if report is None:
            raise HTTPException(404, "Report not found (reports are kept in memory).")
        return report

    @app.get("/health")
    def health(service: Svc) -> dict:
        return {"status": "ok", "version": __version__, "llm_provider": service.llm.name}

    @app.get("/api/samples")
    def samples(service: Svc) -> list[dict]:
        return service.list_samples()

    @app.post("/api/analyze", response_model=Report)
    async def analyze(
        service: Svc,
        file: Annotated[UploadFile, File(description="CSV file")],
        question: Annotated[str, Form()] = "",
        target: Annotated[str, Form()] = "",
    ) -> Report:
        max_bytes = int(service.settings.max_upload_mb * 1024 * 1024)
        raw = await file.read(max_bytes + 1)
        try:
            # CPU-bound (pandas/sklearn/matplotlib): run off the event loop.
            return await run_in_threadpool(
                service.analyze,
                raw,
                filename=file.filename or "upload.csv",
                question=question.strip()[:1000],
                target=target.strip() or None,
            )
        except DatasetError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/samples/{name}/analyze", response_model=Report)
    async def analyze_sample(service: Svc, name: str, body: SampleRequest | None = None) -> Report:
        body = body or SampleRequest()
        try:
            return await run_in_threadpool(
                service.analyze_sample, name, body.question, body.target or None
            )
        except KeyError as exc:
            raise HTTPException(404, f"Unknown sample '{name}'") from exc
        except DatasetError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/reports/{report_id}", response_model=Report)
    def get_report(service: Svc, report_id: str) -> Report:
        return _get(service, report_id)

    @app.get("/api/reports/{report_id}/html", response_class=HTMLResponse)
    def get_report_html(service: Svc, report_id: str) -> str:
        return render_html(_get(service, report_id))

    @app.get("/api/reports/{report_id}/markdown", response_class=PlainTextResponse)
    def get_report_md(service: Svc, report_id: str) -> str:
        return render_markdown(_get(service, report_id))

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()  # uvicorn multi_agents.api:app
