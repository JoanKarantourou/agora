"""The summary logic of evals/run_prefix_cache.py (no database or Ollama needed)."""

from evals.run_prefix_cache import format_summary, summarize


def record(normal_ms: float | None, busted_ms: float | None,
           normal_tokens: int = 1300, busted_tokens: int = 1550) -> dict:
    return {"normal": {"prompt_eval_ms": normal_ms, "prompt_tokens": normal_tokens},
            "busted": {"prompt_eval_ms": busted_ms, "prompt_tokens": busted_tokens}}


def test_summary_gives_percentiles_per_mode_and_the_saving() -> None:
    records = [record(100.0, 400.0), record(300.0, 200.0), record(200.0, 300.0)]  # unsorted on purpose

    summary = summarize(records)

    assert summary["normal"] == {"n": 3, "prompt_eval_ms_p50": 200.0, "prompt_eval_ms_p95": 290.0,
                                 "prompt_tokens_p50": 1300}
    assert summary["busted"]["prompt_eval_ms_p50"] == 300.0
    assert summary["busted"]["prompt_eval_ms_p95"] == 390.0
    assert summary["saved_p50_ms"] == 100.0
    assert summary["saved_p50_pct"] == 33.3


def test_summary_skips_nulls_per_mode() -> None:
    summary = summarize([record(None, 400.0), record(100.0, 200.0)])

    assert summary["normal"]["n"] == 1
    assert summary["normal"]["prompt_eval_ms_p50"] == 100.0
    assert summary["busted"]["n"] == 2
    assert summary["busted"]["prompt_eval_ms_p50"] == 300.0


def test_summary_of_a_mode_with_no_values_has_no_saving() -> None:
    summary = summarize([record(None, 400.0)])

    assert summary["normal"]["prompt_eval_ms_p50"] is None
    assert summary["saved_p50_ms"] is None
    assert summary["saved_p50_pct"] is None
    assert "Cache saves" not in format_summary(summary, 250)


def test_format_summary_shows_both_modes_the_system_prompt_and_the_saving() -> None:
    text = format_summary(summarize([record(100.0, 400.0)]), 250)

    lines = text.splitlines()
    assert lines[1].split() == ["normal", "1", "100.0", "100.0", "1300.0"]
    assert lines[2].split() == ["busted", "1", "400.0", "400.0", "1550.0"]
    assert "System prompt: 250 tokens" in text
    assert "Cache saves 300.0 ms at p50 (75.0% of busted prompt eval)" in text
