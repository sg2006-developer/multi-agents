"""Application service: validation, caching and orchestration behind the API and the CLI."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

from .config import Settings
from .llm import ResilientLLM, build_llm
from .orchestrator import Orchestrator
from .profiling import DatasetError, read_csv_bytes
from .schemas import Report

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_QUESTIONS = {
    "sales": "How are sales trending, and what drives revenue?",
    "housing": "What drives house prices?",
    "churn": "Which customers are likely to churn, and why?",
}


class AnalysisService:
    def __init__(self, settings: Settings, llm: ResilientLLM | None = None) -> None:
        self.settings = settings
        self.llm = llm or build_llm(settings)
        self.orchestrator = Orchestrator(self.llm)
        self._reports: OrderedDict[str, Report] = OrderedDict()
        self._by_key: dict[str, str] = {}
        self._lock = threading.Lock()

    # Identical (file, question, target, provider) -> same report id; avoids paying for
    # repeated LLM calls when a user re-submits the same upload.
    def _cache_key(self, raw: bytes, question: str, target: str | None) -> str:
        h = hashlib.sha256(raw)
        h.update(f"|{question}|{target}|{self.llm.name}".encode())
        return h.hexdigest()

    def analyze(
        self,
        raw: bytes,
        *,
        filename: str = "dataset.csv",
        question: str = "",
        target: str | None = None,
    ) -> Report:
        max_bytes = int(self.settings.max_upload_mb * 1024 * 1024)
        if len(raw) > max_bytes:
            raise DatasetError(f"File is larger than {self.settings.max_upload_mb} MB.")
        key = self._cache_key(raw, question, target)
        with self._lock:
            if (rid := self._by_key.get(key)) and rid in self._reports:
                self._reports.move_to_end(rid)
                return self._reports[rid]
        df = read_csv_bytes(raw, max_rows=self.settings.max_rows)
        if target and target not in df.columns:
            raise DatasetError(
                f"Target column '{target}' not found. Columns: {', '.join(df.columns)}"
            )
        report = self.orchestrator.run(df, dataset_name=filename, question=question, target=target)
        with self._lock:
            self._reports[report.report_id] = report
            self._by_key[key] = report.report_id
            while len(self._reports) > self.settings.report_cache_size:
                old, _ = self._reports.popitem(last=False)
                self._by_key = {k: v for k, v in self._by_key.items() if v != old}
        return report

    def get(self, report_id: str) -> Report | None:
        with self._lock:
            return self._reports.get(report_id)

    @staticmethod
    def list_samples() -> list[dict]:
        out = []
        for path in sorted(SAMPLES_DIR.glob("*.csv")):
            with path.open(encoding="utf-8") as fh:
                columns = fh.readline().strip().split(",")
            out.append(
                {
                    "name": path.stem,
                    "file": path.name,
                    "columns": columns,
                    "question": SAMPLE_QUESTIONS.get(path.stem, ""),
                    "size_bytes": path.stat().st_size,
                }
            )
        return out

    def analyze_sample(
        self, name: str, question: str | None = None, target: str | None = None
    ) -> Report:
        path = SAMPLES_DIR / f"{name}.csv"
        if name not in {p.stem for p in SAMPLES_DIR.glob("*.csv")}:
            raise KeyError(name)
        return self.analyze(
            path.read_bytes(),
            filename=path.name,
            question=question if question is not None else SAMPLE_QUESTIONS.get(name, ""),
            target=target,
        )
