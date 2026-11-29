"""Startup warm-up: the embedder and the LLM are each called once, and Ollama being down is not fatal."""

import logging

import pytest
from fastapi.testclient import TestClient
from ollama import ResponseError

import app.main as main
from app.config import get_warmup_enabled
from app.rag.llm import OllamaLLM
from app.warmup import warm_up


class FakeEmbedder:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def embed_query(self, question: str) -> list[float]:
        self.questions.append(question)
        return [0.0]


class FakeLLM:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    def warm_up(self) -> None:
        self.calls += 1
        if self.error:
            raise self.error


def test_warm_up_calls_each_model_once_and_logs_the_times(caplog: pytest.LogCaptureFixture) -> None:
    embedder, llm = FakeEmbedder(), FakeLLM()
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        warm_up(embedder, llm)

    assert len(embedder.questions) == 1
    assert llm.calls == 1
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Warm-up: embedder ready in ") for m in messages)
    assert any(m.startswith("Warm-up: LLM ready in ") for m in messages)


@pytest.mark.parametrize("error", [ConnectionError("Failed to connect"), ResponseError("model not found")])
def test_warm_up_only_warns_when_ollama_is_not_ready(
    caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        warm_up(FakeEmbedder(), FakeLLM(error))

    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "LLM skipped" in warning.getMessage()
    assert not any("LLM ready" in r.getMessage() for r in caplog.records)


def test_the_llm_warm_up_asks_for_one_token_with_our_keep_alive() -> None:
    class FakeClient:
        def generate(self, **kwargs) -> None:
            self.kwargs = kwargs

    llm = OllamaLLM(model="m", keep_alive="7m")
    llm.client = FakeClient()
    llm.warm_up()

    assert llm.client.kwargs["model"] == "m"
    assert llm.client.kwargs["options"] == {"num_predict": 1}
    assert llm.client.kwargs["keep_alive"] == "7m"


def test_warmup_is_on_unless_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WARMUP_ENABLED")
    assert get_warmup_enabled() is True
    for value, enabled in [("true", True), ("1", True), ("false", False), ("0", False), ("no", False)]:
        monkeypatch.setenv("WARMUP_ENABLED", value)
        assert get_warmup_enabled() is enabled


def test_startup_warms_up_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder, llm = FakeEmbedder(), FakeLLM()
    monkeypatch.setattr(main.Embedder, "load", classmethod(lambda cls: embedder))
    monkeypatch.setattr(main, "OllamaLLM", lambda: llm)
    monkeypatch.setattr(main, "get_keyword_index", lambda: None)

    with TestClient(main.app):  # runs the lifespan; WARMUP_ENABLED is false from conftest
        pass
    assert (len(embedder.questions), llm.calls) == (0, 0)

    monkeypatch.setenv("WARMUP_ENABLED", "true")
    with TestClient(main.app):
        pass
    assert (len(embedder.questions), llm.calls) == (1, 1)
