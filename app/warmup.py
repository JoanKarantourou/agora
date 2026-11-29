"""Warm the models up at startup, so the first user doesn't wait for them to load.

The embedder's first call pays for CUDA kernels and lazy setup; the LLM's first call makes Ollama
load the model into GPU memory (~11 s cold). Both are done once here instead. Off with
WARMUP_ENABLED=false (tests force it off).
"""

import logging
import time
from typing import Protocol

from ollama import ResponseError

from app.timing import elapsed_ms

# uvicorn's own logger, so these lines show up at INFO next to its startup messages.
log = logging.getLogger("uvicorn.error")
QUESTION = "Is death bad?"


class EmbedsQuestions(Protocol):
    def embed_query(self, question: str) -> list[float]: ...


class WarmsUp(Protocol):
    def warm_up(self) -> None: ...


def warm_up(embedder: EmbedsQuestions, llm: WarmsUp) -> None:
    """Embed one throwaway question and have the LLM generate one token, logging how long each took.

    If Ollama can't be reached (or can't serve the model), log a warning and carry on: the server
    still starts, and the first /ask will report the real error.
    """
    start = time.perf_counter()
    embedder.embed_query(QUESTION)
    log.info("Warm-up: embedder ready in %.1f ms", elapsed_ms(start))

    start = time.perf_counter()
    try:
        llm.warm_up()
    except (ConnectionError, ResponseError) as error:
        log.warning("Warm-up: LLM skipped after %.1f ms, Ollama not ready: %s", elapsed_ms(start), error)
        return
    log.info("Warm-up: LLM ready in %.1f ms", elapsed_ms(start))
