"""The developer dashboard: GET /dev, and the JSON it reads.

- /dev/api/benchmarks: p50/p95 of the main timings from each evals/results/latency_*.json run.
- /dev/api/recent: the timings of the last /ask and /ask/stream requests (see app.recent).
"""

import json
import logging
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import ROOT, get_jaeger_ui_url, get_tracing_enabled
from app.recent import RecentRequest, recent_requests

log = logging.getLogger(__name__)
router = APIRouter()

DEV_PAGE = Path(__file__).resolve().parent / "static" / "dev.html"
RESULTS_DIR = ROOT / "evals" / "results"
# The timings shown for each benchmark run, in display order.
BENCHMARK_FIELDS = ["first_token_ms", "total_ms", "search_ms", "prompt_eval_ms", "gen_ms"]


class Percentiles(BaseModel):
    p50: float | None
    p95: float | None


class BenchmarkRun(BaseModel):
    file: str
    label: str
    run_at: str | None
    questions: int | None
    stats: dict[str, Percentiles]  # one per BENCHMARK_FIELDS entry; None where the run lacks it
    # From the run's single warm-up question ("cold"), left out of stats; shows what warm start saves.
    cold_first_token_ms: float | None
    cold_load_ms: float | None


class RecentEntry(RecentRequest):
    trace_url: str | None  # a link into the Jaeger UI, when the request was traced


def read_benchmark(path: Path) -> BenchmarkRun:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary") or {}
    stats = {
        field: Percentiles(p50=(summary.get(field) or {}).get("p50"),
                           p95=(summary.get(field) or {}).get("p95"))
        for field in BENCHMARK_FIELDS
    }
    cold = (data.get("cold") or {}).get("timings") or {}
    return BenchmarkRun(file=path.name, label=data.get("label") or path.stem,
                        run_at=data.get("run_at"), questions=data.get("questions"), stats=stats,
                        cold_first_token_ms=cold.get("first_token_ms"),
                        cold_load_ms=cold.get("load_ms"))


def load_benchmarks(results_dir: Path) -> list[BenchmarkRun]:
    """Every latency run in results_dir, oldest first. A file that can't be read is skipped."""
    runs = []
    for path in sorted(results_dir.glob("latency_*.json")):
        try:
            runs.append(read_benchmark(path))
        except (OSError, ValueError, AttributeError) as error:
            log.warning("skipping benchmark file %s: %s", path.name, error)
    return sorted(runs, key=lambda run: (run.run_at or "", run.file))


@router.get("/dev", include_in_schema=False)
def dev_page() -> FileResponse:
    return FileResponse(DEV_PAGE, media_type="text/html")


@router.get("/dev/api/benchmarks")
def benchmarks() -> list[BenchmarkRun]:
    return load_benchmarks(RESULTS_DIR)


@router.get("/dev/api/recent")
def recent() -> list[RecentEntry]:
    """Newest first."""
    jaeger = get_jaeger_ui_url() if get_tracing_enabled() else None
    return [
        RecentEntry(**item.model_dump(),
                    trace_url=f"{jaeger}/trace/{item.trace_id}" if jaeger and item.trace_id else None)
        for item in recent_requests.newest_first()
    ]
