import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from fastapi import Depends, FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from opentelemetry import trace
from pydantic import BaseModel, Field

from app.config import get_warmup_enabled
from app.dev import router as dev_router
from app.embeddings import Embedder
from app.hybrid_search import hybrid_search
from app.keyword_search import get_keyword_index
from app.rag.citations import is_citations_only
from app.rag.llm import OllamaLLM
from app.rag.prompt import NOT_FOUND, build_messages
from app.recent import current_trace_id, record_request
from app.search import SearchHit, search_chunks
from app.timing import Stage, Stages, collect, elapsed_ms, stage
from app.tracing import setup_tracing
from app.warmup import warm_up

ASK_PASSAGES = 5
log = logging.getLogger(__name__)
# How /ask retrieves: hybrid_search by default; search_chunks (vector only) can be passed instead.
Search = Callable[[str, int, Embedder], list[SearchHit]]
CHAT_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


class ChatsWithLLM(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Loaded once at startup; every request reuses them.
    app.state.embedder = Embedder.load()
    app.state.llm = OllamaLLM()
    # Build the BM25 index now, so the first /ask doesn't pay for it.
    get_keyword_index()
    if get_warmup_enabled():
        warm_up(app.state.embedder, app.state.llm)
    yield


app = FastAPI(title="Agora", lifespan=lifespan)
setup_tracing(app)  # a no-op unless TRACING_ENABLED is set
app.include_router(dev_router)


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_llm(request: Request) -> ChatsWithLLM:
    return request.app.state.llm


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class Source(BaseModel):
    n: int
    work: str
    section: str
    text: str
    score: float


class StageTimings(BaseModel):
    """The pieces of a request, in ms unless named *_tokens. None when unknown: the stage didn't
    run (no passages, so no LLM call), the search or LLM doesn't report it (fakes in tests,
    vector-only search has no keyword_ms or fuse_ms), or Ollama left that stat out.
    """

    embed_ms: float | None = None  # embedding the question
    vector_ms: float | None = None  # the pgvector query
    keyword_ms: float | None = None  # the BM25 search
    fuse_ms: float | None = None  # the RRF merge
    # From the stats Ollama sends with its final response.
    load_ms: float | None = None  # loading the model (near 0 when it is already loaded)
    prompt_eval_ms: float | None = None
    prompt_tokens: int | None = None
    gen_ms: float | None = None
    gen_tokens: int | None = None


class Timings(StageTimings):
    search_ms: float
    llm_ms: float


class StreamTimings(StageTimings):
    """The "done" event of /ask/stream."""

    search_ms: float
    first_token_ms: float | None
    total_ms: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    timings: Timings


def to_sources(hits: list[SearchHit]) -> list[Source]:
    return [
        Source(n=n, work=h.work, section=h.part, text=h.text, score=h.similarity)
        for n, h in enumerate(hits, start=1)
    ]


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(CHAT_PAGE, media_type="text/html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/search")
def search(
    q: str = Query(min_length=1),
    k: int = Query(5, ge=1, le=50),
    embedder: Embedder = Depends(get_embedder),
) -> list[SearchHit]:
    return search_chunks(q, k, embedder)


class Answered(BaseModel):
    """What the /ask pipeline produced, including the retrieved chunks (the API shows less)."""

    hits: list[SearchHit]
    answer: str
    timings: Timings
    empty_answer: bool = False  # the LLM replied with only citation markers; answer is NOT_FOUND


def answer_question(
    question: str, embedder: Embedder, llm: ChatsWithLLM, search: Search | None = None
) -> Answered:
    """The /ask pipeline: retrieve passages, then answer from them. Also used by the evals.

    search defaults to hybrid_search; pass search_chunks for vector-only retrieval.
    """
    search = search or hybrid_search  # looked up per call, so tests can patch hybrid_search
    with collect() as stages:  # search_ms and llm_ms are stages too, each timed once
        with stage("search_ms"):
            hits = search(question, ASK_PASSAGES, embedder)

        if hits:
            with stage("llm_ms"):
                answer = llm.chat(build_messages(question, hits))
        else:
            # With nothing to ground an answer in, skip the LLM rather than let it answer from memory.
            answer, stages["llm_ms"] = NOT_FOUND, 0.0

    # An answer of just "[1]" says nothing a reader can check, so it counts as a refusal.
    empty_answer = is_citations_only(answer)
    if empty_answer:
        log.warning("empty_answer: %r for question %r", answer, question)
        answer = NOT_FOUND

    return Answered(hits=hits, answer=answer, empty_answer=empty_answer,
                    timings=Timings(**stages))


@app.post("/ask")
def ask(
    body: AskRequest,
    embedder: Embedder = Depends(get_embedder),
    llm: ChatsWithLLM = Depends(get_llm),
) -> AskResponse:
    start = time.perf_counter()
    result = answer_question(body.question, embedder, llm)
    record_request("/ask", body.question, elapsed_ms(start), result.timings.model_dump(),
                   current_trace_id())
    return AskResponse(answer=result.answer, sources=to_sources(result.hits), timings=result.timings)


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(
    body: AskRequest,
    embedder: Embedder = Depends(get_embedder),
    llm: ChatsWithLLM = Depends(get_llm),
) -> AsyncIterator[ServerSentEvent]:
    """Events, in order: "sources" (list), "token" (one per text piece), "done" (timings).

    Every data field is JSON, so a token is a quoted string and may contain newlines.
    """
    start = time.perf_counter()
    trace_id = current_trace_id()  # read now, while the request's span is current
    stages: Stages = {}
    # Search is blocking (embedding + psycopg), so it runs in a worker thread, collecting there.
    # The span is current only across this await, never across a yield.
    with stage("search_ms") as searched:
        hits = await run_in_threadpool(search_collecting, stages, body.question, embedder)
    search_ms = searched.ms
    yield ServerSentEvent(event="sources", data=[s.model_dump() for s in to_sources(hits)])

    first_token_ms = None
    if hits:
        # Tokens are yielded out to the client between parts, so the llm span is started and
        # stopped by hand rather than held open as the current span across the yields.
        llm_stage = Stage("llm_ms").start()
        try:
            async for token in stream_collecting(llm, llm_stage, stages,
                                                 build_messages(body.question, hits)):
                if first_token_ms is None:
                    first_token_ms = elapsed_ms(start)
                    llm_stage.event("first_token", {"first_token_ms": first_token_ms})
                yield ServerSentEvent(event="token", data=token)
        finally:
            llm_stage.stop()
    else:
        # With nothing to ground an answer in, skip the LLM rather than let it answer from memory.
        first_token_ms = elapsed_ms(start)
        yield ServerSentEvent(event="token", data=NOT_FOUND)

    timings = StreamTimings(search_ms=search_ms, first_token_ms=first_token_ms,
                            total_ms=elapsed_ms(start), **stages)
    record_request("/ask/stream", body.question, timings.total_ms, timings.model_dump(), trace_id)
    yield ServerSentEvent(event="done", data=timings.model_dump())


def search_collecting(stages: Stages, question: str, embedder: Embedder) -> list[SearchHit]:
    """hybrid_search, adding its stage timings to stages."""
    with collect() as recorded:
        hits = hybrid_search(question, ASK_PASSAGES, embedder)
    stages.update(recorded)
    return hits


async def stream_collecting(
    llm: ChatsWithLLM, llm_stage: Stage, stages: Stages, messages: list[dict[str, str]]
) -> AsyncIterator[str]:
    """llm.stream, adding the stats it records to stages and to the llm span's attributes.

    collect() and the llm span are only current while the LLM produces the next part, never
    while the caller holds a token, so the ContextVars are always set and reset in the same step.
    """
    parts = llm.stream(messages).__aiter__()
    while True:
        with collect() as recorded, trace.use_span(llm_stage.span, end_on_exit=False):
            try:
                token = await parts.__anext__()
            except StopAsyncIteration:
                token = None
        stages.update(recorded)
        if token is None:
            return
        yield token
