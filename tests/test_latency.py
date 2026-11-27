"""The percentile and summary logic of evals/run_latency.py (no server needed)."""

import pytest

from evals.run_latency import FIELDS, format_summary, percentile, summarize, summarize_field


def test_percentile_interpolates_between_nearest_ranks() -> None:
    values = [40.0, 10.0, 30.0, 20.0]  # unsorted on purpose
    assert percentile(values, 0) == 10.0
    assert percentile(values, 50) == 25.0  # halfway between 20 and 30
    assert percentile(values, 100) == 40.0
    assert percentile(values, 95) == pytest.approx(38.5)  # pos 2.85: 30 + 0.85 * 10


def test_percentile_of_one_value_is_that_value() -> None:
    assert percentile([7.0], 50) == percentile([7.0], 95) == 7.0


def test_percentile_matches_numpy_default_on_thirty_values() -> None:
    values = [float(v) for v in range(1, 31)]
    # numpy.percentile(range(1, 31), [50, 95]) -> 15.5, 28.55
    assert percentile(values, 50) == pytest.approx(15.5)
    assert percentile(values, 95) == pytest.approx(28.55)


def test_percentile_of_no_values_is_an_error() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_field_skips_and_counts_nulls_and_rounds() -> None:
    assert summarize_field([10.0, None, 20.04, None, 30.0]) == {
        "n": 3, "nulls": 2, "p50": 20.0, "p95": 29.0, "max": 30.0}


def test_summarize_field_with_only_nulls_has_no_stats() -> None:
    assert summarize_field([None, None]) == {"n": 0, "nulls": 2, "p50": None, "p95": None, "max": None}


def test_summarize_covers_every_field_and_counts_missing_keys_as_null() -> None:
    timings = [
        {"first_token_ms": 100.0, "total_ms": 900.0, "search_ms": 20.0, "load_ms": 3.0},
        {"first_token_ms": 300.0, "total_ms": 1100.0, "search_ms": 40.0, "load_ms": None},
    ]

    summary = summarize(timings)

    assert list(summary) == FIELDS
    assert summary["first_token_ms"] == {"n": 2, "nulls": 0, "p50": 200.0, "p95": 290.0, "max": 300.0}
    assert summary["load_ms"] == {"n": 1, "nulls": 1, "p50": 3.0, "p95": 3.0, "max": 3.0}
    assert summary["gen_tokens"] == {"n": 0, "nulls": 2, "p50": None, "p95": None, "max": None}


def test_format_summary_shows_a_row_per_field_with_null_counts() -> None:
    text = format_summary(summarize([{"total_ms": 900.0}, {"total_ms": 1100.0}]))

    lines = text.splitlines()
    assert len(lines) == 1 + len(FIELDS)
    total = next(line for line in lines if line.startswith("total_ms"))
    assert total.split() == ["total_ms", "1000.0", "1090.0", "1100.0", "0/2"]
    embed = next(line for line in lines if line.startswith("embed_ms"))
    assert embed.split() == ["embed_ms", "-", "-", "-", "2/2"]
