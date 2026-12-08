"""Settings read from the environment, with a local .env file as a fallback."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# Variables already set in the environment win over the .env file.
load_dotenv(ROOT / ".env")


def get_ollama_model() -> str:
    return os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")


def get_ollama_url() -> str:
    return os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


def get_ollama_keep_alive() -> str:
    """How long Ollama keeps the model loaded after a call (Ollama's own default is 5m)."""
    return os.environ.get("OLLAMA_KEEP_ALIVE", "30m")


def get_tracing_enabled() -> bool:
    """Whether to export OpenTelemetry traces (off unless TRACING_ENABLED is true, 1 or yes)."""
    return os.environ.get("TRACING_ENABLED", "").strip().lower() in {"1", "true", "yes"}


def get_jaeger_ui_url() -> str:
    """Where the /dev page links traces to (the Jaeger UI from compose.yaml by default)."""
    return os.environ.get("JAEGER_UI_URL", "http://127.0.0.1:16686").rstrip("/")


def get_warmup_enabled() -> bool:
    """Whether startup warms up the embedder and the LLM (on unless WARMUP_ENABLED is false, 0 or no)."""
    return os.environ.get("WARMUP_ENABLED", "").strip().lower() not in {"0", "false", "no"}


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env or export it")
    return url
