"""Command line: `multi-agents analyze data.csv -q "What drives price?" -o report.html`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import get_settings
from .logging_setup import configure_logging
from .profiling import DatasetError
from .render import render_html, render_markdown
from .service import AnalysisService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="multi-agents", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse a CSV file")
    a.add_argument("csv", type=Path)
    a.add_argument("-q", "--question", default="")
    a.add_argument("-t", "--target", default=None, help="column to model")
    a.add_argument("-o", "--out", type=Path, help="write report (.html, .md or .json)")
    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("multi_agents.api:app", host=args.host, port=args.port)
        return 0

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    service = AnalysisService(settings)
    try:
        report = service.analyze(
            args.csv.read_bytes(),
            filename=args.csv.name,
            question=args.question,
            target=args.target,
        )
    except (DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(render_markdown(report))
    if args.out:
        suffix = args.out.suffix.lower()
        text = (
            render_html(report)
            if suffix in (".html", ".htm")
            else report.model_dump_json(indent=2)
            if suffix == ".json"
            else render_markdown(report)
        )
        args.out.write_text(text, encoding="utf-8")
        print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
