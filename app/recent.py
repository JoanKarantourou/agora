"""The timings of the last few /ask and /ask/stream requests, kept in memory for the /dev page.

A fixed-size buffer: once full, each new request pushes out the oldest. /ask runs in a worker
thread and /ask/stream on the event loop, so adding and reading take a lock. Nothing is saved;
a restart starts empty.
"""

import threading
from collections import deque
from datetime import datetime

from opentelemetry import trace
from pydantic import BaseModel

RECENT_SIZE = 20
QUESTION_CHARS = 300  # longer questions are cut, so one request can't hold much memory


class RecentRequest(BaseModel):
    endpoint: str  # "/ask" or "/ask/stream"
    question: str
    at: str  # when it finished, local time, ISO 8601 to the second
    total_ms: float
    search_ms: float | None = None
    prompt_eval_ms: float | None = None
    gen_ms: float | None = None
    gen_tokens: int | None = None
    first_token_ms: float | None = None  # /ask/stream only
    trace_id: str | None = None  # 32 hex digits, when tracing is on


class RecentRequests:
    """The newest `size` requests; thread-safe."""

    def __init__(self, size: int = RECENT_SIZE) -> None:
        self._items: deque[RecentRequest] = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, item: RecentRequest) -> None:
        with self._lock:
            self._items.append(item)

    def newest_first(self) -> list[RecentRequest]:
        with self._lock:
            return list(reversed(self._items))

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


recent_requests = RecentRequests()


def record_request(endpoint: str, question: str, total_ms: float,
                   timings: dict[str, float | int | None], trace_id: str | None) -> None:
    """Add a finished request to recent_requests; timings may hold any stage fields."""
    recent_requests.add(RecentRequest(
        endpoint=endpoint,
        question=question[:QUESTION_CHARS],
        at=datetime.now().isoformat(timespec="seconds"),
        total_ms=total_ms,
        search_ms=timings.get("search_ms"),
        prompt_eval_ms=timings.get("prompt_eval_ms"),
        gen_ms=timings.get("gen_ms"),
        gen_tokens=timings.get("gen_tokens"),
        first_token_ms=timings.get("first_token_ms"),
        trace_id=trace_id,
    ))


def current_trace_id() -> str | None:
    """The trace id of the current span as Jaeger shows it, or None when tracing is off."""
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None
