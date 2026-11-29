"""Per-request stage timings: how long each piece of /ask took, as numbers and as trace spans.

A request opens collect(); code deeper down (search, LLM) wraps its pieces in stage(name) or
calls record(). Outside collect() the numbers go nowhere, so /search, the evals and scripts get the
same results as before. A ContextVar keeps concurrent requests apart; the dict itself is shared,
so values recorded in a worker thread (run_in_threadpool copies the context) still land.

Each stage is also an OpenTelemetry span named after it without "_ms" (search_ms -> "search").
One clock times both: perf_counter gives the ms value and, shifted by a fixed wall-clock offset,
the span's start and end. With tracing off (no SDK set up, see app.tracing) the spans are no-ops.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from opentelemetry import trace

Stages = dict[str, float | int | None]

_stages: ContextVar[Stages | None] = ContextVar("stages", default=None)
tracer = trace.get_tracer("agora")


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


def record(**values: float | int | None) -> None:
    """Record values (e.g. stats the LLM reports) if timings are being collected, and put the
    known ones on the current span as attributes."""
    stages = _stages.get()
    if stages is not None:
        stages.update(values)
    trace.get_current_span().set_attributes({k: v for k, v in values.items() if v is not None})


def _take_anchor() -> tuple[int, int]:
    """A (wall clock, perf_counter) pair, both in ns, read at the same moment.

    time.time_ns() can tick only every 15.6 ms (Windows before Python 3.13), so it is read right
    after a tick, where it is exact. Spans then get their times from perf_counter plus this
    offset: precise everywhere, and a child span can never start before its parent.
    """
    first = time.time_ns()
    while (wall := time.time_ns()) == first:
        pass
    return wall, time.perf_counter_ns()


_anchor = _take_anchor()
RESYNC_NS = 50_000_000  # re-anchor if the wall clock drifts or is set this far from perf_counter


def _wall_ns(perf_ns: int) -> int:
    """perf_counter time perf_ns as wall clock time, for span timestamps."""
    global _anchor
    wall, perf = _anchor
    if abs(time.time_ns() - (wall + perf_ns - perf)) > RESYNC_NS:
        _anchor = wall, perf = _take_anchor()
    return wall + perf_ns - perf


def precise_time_ns() -> int:
    """The wall clock time now, in ns, as precise as perf_counter."""
    return _wall_ns(time.perf_counter_ns())


class Stage:
    """One timed piece of a request: a span plus its duration in ms, from a single clock.

    Use stage(name) as a context manager when the piece fits in one block; it makes the span
    current so nested stages become its children. Call start() and stop() directly when it
    can't, e.g. an LLM stream that yields tokens in between; the span is then not current.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.ms: float | None = None  # set by stop()
        self.span: trace.Span = trace.INVALID_SPAN

    def start(self) -> "Stage":
        self._start_perf_ns = time.perf_counter_ns()
        self._start_wall_ns = _wall_ns(self._start_perf_ns)
        self.span = tracer.start_span(self.name.removesuffix("_ms"), start_time=self._start_wall_ns)
        return self

    def event(self, name: str, attributes: dict[str, float | int] | None = None) -> None:
        """Mark a moment on the span, timestamped by the same clock as the span itself."""
        self.span.add_event(name, attributes, timestamp=precise_time_ns())

    def stop(self) -> float:
        """End the span, record name = duration in ms, and return the duration."""
        duration_ns = time.perf_counter_ns() - self._start_perf_ns
        self.span.end(end_time=self._start_wall_ns + duration_ns)
        self.ms = round(duration_ns / 1_000_000, 1)
        stages = _stages.get()
        if stages is not None:
            stages[self.name] = self.ms
        return self.ms


@contextmanager
def stage(name: str) -> Iterator[Stage]:
    """Time the block as name (in ms) and trace it as a span; the Stage's .ms is set on exit."""
    timed = Stage(name).start()
    try:
        with trace.use_span(timed.span, end_on_exit=False, record_exception=True,
                            set_status_on_exception=True):
            yield timed
    finally:
        timed.stop()
