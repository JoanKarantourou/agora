"""Per-request stage timings: how long each piece of /ask took.

A request opens collect(); code deeper down (search, LLM) wraps its pieces in stage(name) or
calls record(). Outside collect() both do nothing, so /search, the evals and scripts pay nothing
and their results are unchanged. A ContextVar keeps concurrent requests apart; the dict itself is
shared, so values recorded in a worker thread (run_in_threadpool copies the context) still land.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

Stages = dict[str, float | int | None]

_stages: ContextVar[Stages | None] = ContextVar("stages", default=None)


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def ns_to_ms(ns: int | None) -> float | None:
    """Ollama reports durations in nanoseconds."""
    return None if ns is None else round(ns / 1_000_000, 1)


@contextmanager
def collect() -> Iterator[Stages]:
    """Collect the stage timings recorded inside this block into the yielded dict."""
    stages: Stages = {}
    token = _stages.set(stages)
    try:
        yield stages
    finally:
        _stages.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Record how long the block took as name (in ms), if timings are being collected."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record(**{name: elapsed_ms(start)})


def record(**values: float | int | None) -> None:
    """Record values directly (e.g. stats the LLM reports), if timings are being collected."""
    stages = _stages.get()
    if stages is not None:
        stages.update(values)
