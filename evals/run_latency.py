"""Measure /ask/stream latency on a running server, stage by stage.

Sends one warm-up question (recorded as "cold", left out of the stats), then every golden-set
question, one at a time, to POST /ask/stream, and reads the timings from each "done" event.
For each timing it reports p50, p95 and max over the questions, skipping nulls and counting them.
Percentiles interpolate linearly between the two nearest values, as numpy's default does.

Saves the raw per-question timings and the summary to evals/results/latency_<label>_<date>.json.
The server must already be running (e.g. `uv run uvicorn app.main:app`); --url points at it.
"""

import argparse
import json
import math
import sys
import time
from datetime import date, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_SET = ROOT / "evals" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"
DEFAULT_URL = "http://127.0.0.1:8000"
# Not in the golden set, so warming up doesn't prime Ollama's prompt cache for a measured question.
WARMUP_QUESTION = "What is Socrates accused of?"
TIMEOUT_S = 300  # a cold start (loading the model) can take a while

# The "done" event's fields, in the order they are reported. Token counts are summarized too.
FIELDS = ["first_token_ms", "total_ms", "search_ms",
          "embed_ms", "vector_ms", "keyword_ms", "fuse_ms",
          "load_ms", "prompt_eval_ms", "gen_ms", "prompt_tokens", "gen_tokens"]


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100) of values, interpolating linearly between nearest ranks."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize_field(values: list[float | None]) -> dict:
    """p50, p95 and max of the non-null values (rounded to 1 decimal), and how many were null."""
    known = [v for v in values if v is not None]
    stats = {"n": len(known), "nulls": len(values) - len(known)}
    if not known:
        return stats | {"p50": None, "p95": None, "max": None}
    return stats | {"p50": round(percentile(known, 50), 1), "p95": round(percentile(known, 95), 1),
                    "max": round(max(known), 1)}


def summarize(timings: list[dict]) -> dict[str, dict]:
    """Per-field stats over the measured questions' "done" timings; a missing key counts as null."""
    return {field: summarize_field([t.get(field) for t in timings]) for field in FIELDS}


def format_summary(summary: dict[str, dict]) -> str:
    lines = [f"{'':16}{'p50':>10}{'p95':>10}{'max':>10}   nulls"]
    for field, s in summary.items():
        cells = "".join(f"{'-' if s[k] is None else s[k]:>10}" for k in ("p50", "p95", "max"))
        lines.append(f"{field:16}{cells}   {s['nulls']}/{s['n'] + s['nulls']}")
    return "\n".join(lines)


def done_timings(client: httpx.Client, url: str, question: str) -> dict:
    """Ask one question over /ask/stream and return the "done" event's data."""
    event, data = None, []
    with client.stream("POST", f"{url}/ask/stream", json={"question": question}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data.append(line.removeprefix("data:").removeprefix(" "))
            elif not line:  # a blank line ends an event
                if event == "done":
                    return json.loads("\n".join(data))
                event, data = None, []
    if event == "done":  # the stream ended without a trailing blank line
        return json.loads("\n".join(data))
    raise RuntimeError(f"no done event for question {question!r}")


def measure(client: httpx.Client, url: str, question: str) -> dict:
    start = time.perf_counter()
    timings = done_timings(client, url, question)
    # Seen from outside the server: includes HTTP and SSE overhead, a check on total_ms.
    timings["client_total_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True,
                        help="names the run in the results file: latency_<label>_<date>.json")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"the running server (default {DEFAULT_URL})")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    entries = [json.loads(line) for line in GOLDEN_SET.open(encoding="utf-8") if line.strip()]
    with httpx.Client(timeout=TIMEOUT_S) as client:
        cold = {"question": WARMUP_QUESTION, "timings": measure(client, url, WARMUP_QUESTION)}
        print(f"  cold: total {cold['timings']['total_ms']} ms", file=sys.stderr, flush=True)
        records = []
        for entry in entries:
            records.append({"id": entry["id"], "type": entry["type"],
                            "timings": measure(client, url, entry["question"])})
            print(f"  {entry['id']} done", file=sys.stderr, flush=True)

    summary = summarize([r["timings"] for r in records])
    results = {"label": args.label, "url": url, "run_at": datetime.now().isoformat(timespec="seconds"),
               "questions": len(records), "summary": summary, "cold": cold, "records": records}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"latency_{args.label}_{date.today().isoformat()}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    ct = cold["timings"]
    print(f"Latency ({args.label}), {len(records)} questions via {url}/ask/stream, times in ms\n")
    print(format_summary(summary))
    print(f"\nCold (warm-up, not in the stats): first token {ct['first_token_ms']}, "
          f"total {ct['total_ms']}, load {ct.get('load_ms')}")
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
