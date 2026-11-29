"""Trace spans built from the stage timings. Spans go to an in-memory exporter, never to Jaeger."""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import app.main as main
import app.timing as timing
from app.timing import collect, precise_time_ns, stage
from app.tracing import setup_tracing
from tests.test_ask import parse_sse
from tests.test_timing import EXPECTED_LLM_STAGES, FakeEmbedder, fake_db, ollama_llm  # noqa: F401

SEARCH_CHILDREN = {"embed", "vector", "keyword", "fuse"}
QUESTION = {"question": "Is death bad?"}


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Spans from app.timing, kept in memory. Leaves the global tracer provider alone."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(timing, "tracer", provider.get_tracer("test"))
    return exporter


def by_name(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    finished = exporter.get_finished_spans()
    assert len({s.name for s in finished}) == len(finished), "each span name should appear once"
    return {s.name: s for s in finished}


def test_tracing_is_off_unless_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    app = FastAPI()
    for value in ["", "false", "0", "no"]:
        monkeypatch.setenv("TRACING_ENABLED", value)
        assert setup_tracing(app) is False
    assert app.user_middleware == []


def test_precise_time_ns_follows_the_wall_clock() -> None:
    # Within the wall clock's own resolution plus the resync threshold.
    assert abs(precise_time_ns() - time.time_ns()) < 70_000_000


def test_a_stage_is_one_span_timed_by_the_same_clock(spans: InMemorySpanExporter) -> None:
    with collect() as stages:
        with stage("search_ms") as outer:
            with stage("embed_ms"):
                sum(range(10_000))

    found = by_name(spans)
    assert set(found) == {"search", "embed"}
    assert found["embed"].parent.span_id == found["search"].context.span_id
    for name, span in [("search_ms", found["search"]), ("embed_ms", found["embed"])]:
        assert round((span.end_time - span.start_time) / 1_000_000, 1) == stages[name]
    assert outer.ms == stages["search_ms"]


@pytest.fixture
def client(fake_db, ollama_llm):  # noqa: F811
    main.app.dependency_overrides[main.get_embedder] = FakeEmbedder
    main.app.dependency_overrides[main.get_llm] = lambda: ollama_llm
    try:
        yield TestClient(main.app)
    finally:
        main.app.dependency_overrides.clear()


def assert_search_and_llm_spans(found: dict[str, ReadableSpan]) -> None:
    assert set(found) == {"search", "llm"} | SEARCH_CHILDREN
    search = found["search"]
    for child in SEARCH_CHILDREN:
        assert found[child].parent.span_id == search.context.span_id
        # Inside their parent, even where the wall clock is coarse (Windows, Python < 3.13).
        assert search.start_time <= found[child].start_time <= found[child].end_time <= search.end_time
    in_order = [found[name] for name in ["embed", "vector", "keyword", "fuse", "llm"]]
    assert all(a.end_time <= b.start_time for a, b in zip(in_order, in_order[1:]))
    # search and llm are siblings, and the llm span carries Ollama's stats, not child spans.
    assert found["llm"].parent == found["search"].parent
    assert dict(found["llm"].attributes) == EXPECTED_LLM_STAGES


def test_ask_traces_search_with_its_stages_and_the_llm_with_ollamas_stats(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    timings = client.post("/ask", json=QUESTION).json()["timings"]

    found = by_name(spans)
    assert_search_and_llm_spans(found)
    for name in ["search", "llm"] + sorted(SEARCH_CHILDREN):
        span = found[name]
        assert round((span.end_time - span.start_time) / 1_000_000, 1) == timings[f"{name}_ms"]


def test_ask_stream_traces_the_same_spans_and_marks_the_first_token(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    # Search runs in a worker thread here, so this also checks its child spans keep their parent.
    done = parse_sse(client.post("/ask/stream", json=QUESTION).text)[-1][1]

    found = by_name(spans)
    assert_search_and_llm_spans(found)
    (event,) = found["llm"].events
    assert event.name == "first_token"
    assert event.attributes["first_token_ms"] == done["first_token_ms"]
    assert found["llm"].start_time <= event.timestamp <= found["llm"].end_time


def test_ask_without_passages_has_no_llm_span(
    client: TestClient, spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "hybrid_search", lambda question, k, embedder: [])

    assert client.post("/ask", json=QUESTION).json()["timings"]["llm_ms"] == 0.0
    assert set(by_name(spans)) == {"search"}
