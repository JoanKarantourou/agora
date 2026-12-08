"""The /dev dashboard: the recent-requests buffer and the JSON endpoints behind the page."""

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import app.dev as dev
import app.main as main
from app.recent import (QUESTION_CHARS, RecentRequest, RecentRequests, current_trace_id,
                        record_request, recent_requests)
from tests.test_ask import client as ask_client  # noqa: F401  (the faked /ask fixture)
from tests.test_ask import parse_sse


def entry(n: int) -> RecentRequest:
    return RecentRequest(endpoint="/ask", question=f"q{n}", at="2026-12-08T10:00:00", total_ms=n)


@pytest.fixture(autouse=True)
def empty_buffer():
    recent_requests.clear()
    yield
    recent_requests.clear()


# --- The buffer -------------------------------------------------------------------------------

def test_the_buffer_keeps_only_the_newest_and_lists_them_newest_first() -> None:
    buffer = RecentRequests(size=3)
    for n in range(5):
        buffer.add(entry(n))

    assert [r.question for r in buffer.newest_first()] == ["q4", "q3", "q2"]


def test_the_buffer_takes_adds_from_many_threads() -> None:
    buffer = RecentRequests(size=20)

    def add_many(start: int) -> None:
        for n in range(start, start + 500):
            buffer.add(entry(n))
            buffer.newest_first()  # reading while others write must not fail

    threads = [threading.Thread(target=add_many, args=(i * 500,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    items = buffer.newest_first()
    assert len(items) == 20
    assert len({r.question for r in items}) == 20


def test_current_trace_id_is_none_without_tracing_and_hex_inside_a_span() -> None:
    assert current_trace_id() is None

    with TracerProvider().get_tracer("test").start_as_current_span("request") as span:
        trace_id = current_trace_id()

    assert trace_id == trace.format_trace_id(span.get_span_context().trace_id)
    assert len(trace_id) == 32


# --- Requests are recorded --------------------------------------------------------------------

def test_ask_and_ask_stream_are_recorded(ask_client) -> None:  # noqa: F811
    http, _, _ = ask_client

    http.post("/ask", json={"question": "Is death bad?"})
    events = parse_sse(http.post("/ask/stream", json={"question": "x" * 1000}).text)

    newest, oldest = http.get("/dev/api/recent").json()
    assert newest["endpoint"] == "/ask/stream"
    assert newest["question"] == "x" * QUESTION_CHARS
    done = events[-1][1]
    assert newest["total_ms"] == done["total_ms"]
    assert newest["first_token_ms"] == done["first_token_ms"]
    assert oldest["endpoint"] == "/ask"
    assert oldest["question"] == "Is death bad?"
    assert oldest["total_ms"] >= oldest["search_ms"] >= 0
    assert oldest["first_token_ms"] is None
    for r in (newest, oldest):
        # The fakes report no Ollama stats, and tracing is off in tests.
        assert r["prompt_eval_ms"] is None and r["gen_ms"] is None and r["gen_tokens"] is None
        assert r["trace_id"] is None and r["trace_url"] is None


def test_record_request_keeps_the_dashboard_fields_including_gen_tokens() -> None:
    record_request("/ask/stream", "Is death bad?", 1200.0,
                   {"search_ms": 20.0, "prompt_eval_ms": 400.0, "gen_ms": 700.0, "gen_tokens": 54,
                    "first_token_ms": 450.0, "embed_ms": 8.0}, "ab" * 16)

    (item,) = recent_requests.newest_first()
    assert item.model_dump(exclude={"at"}) == {
        "endpoint": "/ask/stream", "question": "Is death bad?", "total_ms": 1200.0,
        "search_ms": 20.0, "prompt_eval_ms": 400.0, "gen_ms": 700.0, "gen_tokens": 54,
        "first_token_ms": 450.0, "trace_id": "ab" * 16,
    }


def test_a_rejected_question_is_not_recorded(ask_client) -> None:  # noqa: F811
    http, _, _ = ask_client

    http.post("/ask", json={"question": ""})

    assert http.get("/dev/api/recent").json() == []


# --- /dev/api/recent and the page -------------------------------------------------------------

client = TestClient(main.app)


def test_recent_links_traces_to_jaeger_only_when_tracing_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    recent_requests.add(entry(1).model_copy(update={"trace_id": "ab" * 16}))
    recent_requests.add(entry(2))

    assert [r["trace_url"] for r in client.get("/dev/api/recent").json()] == [None, None]

    monkeypatch.setenv("TRACING_ENABLED", "true")
    monkeypatch.setenv("JAEGER_UI_URL", "http://jaeger:16686/")
    traced, untraced = reversed(client.get("/dev/api/recent").json())
    assert traced["trace_url"] == "http://jaeger:16686/trace/" + "ab" * 16
    assert untraced["trace_url"] is None


def test_dev_serves_the_dashboard_page() -> None:
    response = client.get("/dev")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/dev/api/benchmarks" in response.text
    assert "/dev/api/recent" in response.text


# --- /dev/api/benchmarks ----------------------------------------------------------------------

def write_run(directory: Path, name: str, label: str, run_at: str, p50: float,
              cold: dict | None = None) -> None:
    summary = {field: {"n": 30, "nulls": 0, "p50": p50, "p95": p50 * 2, "max": p50 * 3}
               for field in ["first_token_ms", "total_ms", "search_ms", "prompt_eval_ms", "gen_ms",
                             "embed_ms"]}
    summary["gen_ms"] = {"n": 0, "nulls": 30, "p50": None, "p95": None, "max": None}
    run = {"label": label, "run_at": run_at, "questions": 30, "summary": summary}
    if cold is not None:
        run["cold"] = {"question": "What is Socrates accused of?", "timings": cold}
    (directory / name).write_text(json.dumps(run), encoding="utf-8")


def test_benchmarks_reads_each_latency_run_oldest_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    write_run(tmp_path, "latency_zeta_2026-11-27.json", "zeta", "2026-11-27T14:00:00", 100.0,
              cold={"first_token_ms": 12210.0, "load_ms": 11449.9, "total_ms": 12774.9})
    write_run(tmp_path, "latency_alpha_2026-11-29.json", "alpha", "2026-11-29T09:00:00", 50.0)
    (tmp_path / "latency_broken_2026-11-30.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "retrieval_2026-11-19.json").write_text("{}", encoding="utf-8")  # not a latency run
    monkeypatch.setattr(dev, "RESULTS_DIR", tmp_path)

    with caplog.at_level("WARNING", logger="app.dev"):
        runs = client.get("/dev/api/benchmarks").json()

    assert [r["label"] for r in runs] == ["zeta", "alpha"]
    zeta = runs[0]
    assert zeta["file"] == "latency_zeta_2026-11-27.json"
    assert zeta["run_at"] == "2026-11-27T14:00:00"
    assert zeta["questions"] == 30
    assert list(zeta["stats"]) == dev.BENCHMARK_FIELDS  # embed_ms is left out
    assert zeta["stats"]["total_ms"] == {"p50": 100.0, "p95": 200.0}
    assert zeta["stats"]["gen_ms"] == {"p50": None, "p95": None}
    assert zeta["cold_first_token_ms"] == 12210.0
    assert zeta["cold_load_ms"] == 11449.9
    alpha = runs[1]  # written without a cold entry
    assert alpha["cold_first_token_ms"] is None and alpha["cold_load_ms"] is None
    assert "latency_broken_2026-11-30.json" in caplog.text


def test_benchmarks_reads_the_committed_results() -> None:
    runs = client.get("/dev/api/benchmarks").json()

    assert "baseline" in [r["label"] for r in runs]
    assert all(r["stats"]["total_ms"]["p50"] is not None for r in runs)
    assert all(r["cold_first_token_ms"] is not None and r["cold_load_ms"] is not None for r in runs)
