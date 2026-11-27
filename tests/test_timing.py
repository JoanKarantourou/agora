"""Stage timings: recorded by search and the LLM, reported by /ask and /ask/stream."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from ollama import ChatResponse, Message

import app.hybrid_search as hybrid
import app.main as main
import app.search as search
from app.hybrid_search import hybrid_search, rrf_merge
from app.rag.llm import OllamaLLM
from app.search import SearchHit
from app.timing import collect, ns_to_ms, record, stage
from tests.test_ask import parse_sse

ROWS = [
    ("a-001", "Plato", "Apology", "penalty", 0.61, "The unexamined life is not worth living."),
    ("a-002", "Plato", "Apology", "final", 0.55, "Death is either a dreamless sleep or a journey."),
]
VECTOR = [SearchHit(chunk_id=r[0], author=r[1], work=r[2], part=r[3], similarity=r[4], text=r[5])
          for r in ROWS]
KEYWORD = [VECTOR[1].model_copy(update={"similarity": 7.2})]

# What Ollama sends with its final response, in nanoseconds.
OLLAMA_STATS = {"load_duration": 12_345_678, "prompt_eval_duration": 250_000_000,
                "prompt_eval_count": 812, "eval_duration": 1_499_950_000, "eval_count": 64}
EXPECTED_LLM_STAGES = {"load_ms": 12.3, "prompt_eval_ms": 250.0, "prompt_tokens": 812,
                       "gen_ms": 1500.0, "gen_tokens": 64}


def test_ns_to_ms_rounds_to_one_decimal_and_keeps_none() -> None:
    assert ns_to_ms(1_234_567) == 1.2
    assert ns_to_ms(0) == 0.0
    assert ns_to_ms(None) is None


def test_stages_are_recorded_only_inside_collect() -> None:
    with stage("embed_ms"):  # outside collect(): a no-op, not an error
        pass
    record(gen_tokens=3)

    with collect() as stages:
        with stage("embed_ms"):
            pass
        record(gen_tokens=3)

    assert set(stages) == {"embed_ms", "gen_tokens"}
    assert isinstance(stages["embed_ms"], float) and stages["embed_ms"] >= 0
    assert stages["gen_tokens"] == 3


class FakeEmbedder:
    def embed_query(self, question: str) -> list[float]:
        return [0.1, 0.2]


class FakeConnection:
    def execute(self, query: str, params: dict):
        return self

    def fetchall(self) -> list[tuple]:
        return ROWS


@pytest.fixture
def fake_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """search_chunks and keyword_search without a database or BM25 index."""
    @contextmanager
    def connect():
        yield FakeConnection()

    monkeypatch.setattr(search, "connect", connect)
    monkeypatch.setattr(hybrid, "keyword_search", lambda question, k: KEYWORD)


def test_hybrid_search_times_each_step_without_changing_the_results(fake_db) -> None:
    untimed = hybrid_search("Is death bad?", 5, FakeEmbedder())
    with collect() as stages:
        timed = hybrid_search("Is death bad?", 5, FakeEmbedder())

    assert timed == untimed == rrf_merge([VECTOR, KEYWORD], 5)
    assert set(stages) == {"embed_ms", "vector_ms", "keyword_ms", "fuse_ms"}
    assert all(isinstance(v, float) and v >= 0 for v in stages.values())


class FakeClient:
    def chat(self, **kwargs) -> ChatResponse:
        return ChatResponse(message=Message(role="assistant", content="Not worth living [1]."),
                            done=True, **OLLAMA_STATS)


class FakeAsyncClient:
    async def chat(self, **kwargs) -> AsyncIterator[ChatResponse]:
        async def parts() -> AsyncIterator[ChatResponse]:
            yield ChatResponse(message=Message(role="assistant", content="Not worth"))
            yield ChatResponse(message=Message(role="assistant", content=" living [1]."))
            yield ChatResponse(message=Message(role="assistant", content=""), done=True,
                               **OLLAMA_STATS)
        return parts()


@pytest.fixture
def ollama_llm() -> OllamaLLM:
    llm = OllamaLLM(model="test", url="http://localhost:1")  # creating clients doesn't connect
    llm.client = FakeClient()
    llm.async_client = FakeAsyncClient()
    return llm


def test_ollama_chat_records_its_stats_in_ms(ollama_llm: OllamaLLM) -> None:
    with collect() as stages:
        assert ollama_llm.chat([]) == "Not worth living [1]."
    assert stages == EXPECTED_LLM_STAGES


def test_ollama_stream_records_the_stats_of_its_last_part(ollama_llm: OllamaLLM) -> None:
    async def tokens_and_stages():
        with collect() as stages:
            return [token async for token in ollama_llm.stream([])], stages

    tokens, stages = asyncio.run(tokens_and_stages())
    assert tokens == ["Not worth", " living [1]."]
    assert stages == EXPECTED_LLM_STAGES


def test_missing_ollama_stats_stay_none(ollama_llm: OllamaLLM) -> None:
    # Whatever Ollama leaves out of a response is reported as None.
    ollama_llm.client.chat = lambda **kwargs: ChatResponse(
        message=Message(role="assistant", content="Hi [1]."), done=True,
        eval_duration=1_000_000, eval_count=2)
    with collect() as stages:
        ollama_llm.chat([])
    assert stages == {"load_ms": None, "prompt_eval_ms": None, "prompt_tokens": None,
                      "gen_ms": 1.0, "gen_tokens": 2}


@pytest.fixture
def client(fake_db, ollama_llm: OllamaLLM):
    """/ask with the real search and LLM code, faked only at the database and Ollama."""
    main.app.dependency_overrides[main.get_embedder] = FakeEmbedder
    main.app.dependency_overrides[main.get_llm] = lambda: ollama_llm
    try:
        yield TestClient(main.app)
    finally:
        main.app.dependency_overrides.clear()


SEARCH_STAGES = {"embed_ms", "vector_ms", "keyword_ms", "fuse_ms"}


def test_ask_reports_every_stage(client: TestClient) -> None:
    timings = client.post("/ask", json={"question": "Is death bad?"}).json()["timings"]

    assert all(isinstance(timings[name], float) for name in SEARCH_STAGES | {"search_ms", "llm_ms"})
    assert {name: timings[name] for name in EXPECTED_LLM_STAGES} == EXPECTED_LLM_STAGES


def test_ask_stream_reports_every_stage(client: TestClient) -> None:
    # Search runs in a worker thread here, so this also checks its stages make it back.
    events = parse_sse(client.post("/ask/stream", json={"question": "Is death bad?"}).text)

    name, done = events[-1]
    assert name == "done"
    assert all(isinstance(done[name], float) for name in SEARCH_STAGES)
    assert {name: done[name] for name in EXPECTED_LLM_STAGES} == EXPECTED_LLM_STAGES
    assert done["search_ms"] <= done["first_token_ms"] <= done["total_ms"]
