"""Measure how much Ollama's prompt-prefix cache saves on prompt evaluation.

Every golden-set question is retrieved with hybrid_search and built into a prompt with
build_messages, as /ask does, then sent through OllamaLLM.chat twice, in two modes:
  normal  the prompt as /ask sends it. Ollama keeps the last prompt's tokens, so the shared
          system prompt can be reused. Ollama only remembers the previous prompt, so right before
          each normal run an unmeasured call with the system prompt alone puts it in the cache,
          as the previous question would have on the server.
  busted  a unique random line at the very start of the system prompt, so no prefix past the chat
          template's first tokens can be reused.
The order of the two modes alternates question by question, so GPU speed changes hit both equally.

Reports p50/p95 of prompt_eval_ms per mode and the size of the system prompt in tokens (counted
right after unloading the model, so nothing is cached; includes the chat template's wrapper
tokens). Saves to evals/results/prefix_cache_<date>.json. Needs Postgres and Ollama.
"""

import json
import sys
import uuid
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embeddings import Embedder  # noqa: E402
from app.hybrid_search import hybrid_search  # noqa: E402
from app.main import ASK_PASSAGES  # noqa: E402
from app.rag.llm import OllamaLLM  # noqa: E402
from app.rag.prompt import build_messages  # noqa: E402
from app.timing import collect  # noqa: E402
from evals.run_latency import WARMUP_QUESTION, percentile  # noqa: E402

GOLDEN_SET = ROOT / "evals" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"
MODES = ("normal", "busted")

Messages = list[dict[str, str]]


def bust(messages: Messages) -> Messages:
    """The same messages with a unique random line at the very start of the system prompt."""
    system, *rest = messages
    line = f"Request id: {uuid.uuid4().hex}\n\n"
    return [system | {"content": line + system["content"]}, *rest]


def mode_order(i: int) -> tuple[str, str]:
    """Which mode goes first for the i-th question: alternates, normal first on even i."""
    return MODES if i % 2 == 0 else MODES[::-1]


def summarize(records: list[dict]) -> dict[str, dict]:
    """Per mode: how many runs, p50/p95 of prompt_eval_ms and p50 of prompt_tokens (Ollama's
    count of the tokens it evaluated), skipping nulls; plus how much lower normal's p50 is."""
    summary: dict[str, dict] = {}
    for mode in MODES:
        ms = [r[mode]["prompt_eval_ms"] for r in records if r[mode].get("prompt_eval_ms") is not None]
        tokens = [r[mode]["prompt_tokens"] for r in records if r[mode].get("prompt_tokens") is not None]
        summary[mode] = {
            "n": len(ms),
            "prompt_eval_ms_p50": round(percentile(ms, 50), 1) if ms else None,
            "prompt_eval_ms_p95": round(percentile(ms, 95), 1) if ms else None,
            "prompt_tokens_p50": round(percentile(tokens, 50), 1) if tokens else None,
        }
    normal, busted = summary["normal"]["prompt_eval_ms_p50"], summary["busted"]["prompt_eval_ms_p50"]
    summary["saved_p50_ms"] = None if normal is None or busted is None else round(busted - normal, 1)
    summary["saved_p50_pct"] = (None if normal is None or not busted
                                else round(100 * (busted - normal) / busted, 1))
    return summary


def format_summary(summary: dict, system_prompt_tokens: int | None) -> str:
    lines = [f"{'':10}{'n':>5}{'p50 ms':>10}{'p95 ms':>10}{'tokens p50':>13}"]
    for mode in MODES:
        s = summary[mode]
        cells = "".join(f"{'-' if s[k] is None else s[k]:>{w}}" for k, w in
                        [("prompt_eval_ms_p50", 10), ("prompt_eval_ms_p95", 10), ("prompt_tokens_p50", 13)])
        lines.append(f"{mode:10}{s['n']:>5}{cells}")
    lines.append(f"\nSystem prompt: {system_prompt_tokens} tokens (with the chat template's wrapper)")
    if summary["saved_p50_ms"] is not None:
        lines.append(f"Cache saves {summary['saved_p50_ms']} ms at p50 "
                     f"({summary['saved_p50_pct']}% of busted prompt eval)")
    return "\n".join(lines)


def run(llm: OllamaLLM, messages: Messages) -> dict:
    """One chat through OllamaLLM, as /ask makes it; returns the stats Ollama reported."""
    with collect() as stats:
        llm.chat(messages)
    return {k: stats.get(k) for k in ("prompt_eval_ms", "prompt_tokens", "load_ms", "gen_tokens")}


def prime(llm: OllamaLLM, system: dict[str, str]) -> dict:
    """Evaluate the system prompt alone (one token generated), leaving it in Ollama's cache."""
    response = llm.client.chat(model=llm.model, messages=[system], options={"num_predict": 1},
                               keep_alive=llm.keep_alive)
    return {"prompt_tokens": response.prompt_eval_count}


def main() -> None:
    entries = [json.loads(line) for line in GOLDEN_SET.open(encoding="utf-8") if line.strip()]
    embedder = Embedder.load()
    llm = OllamaLLM()

    print("Retrieving passages...", file=sys.stderr, flush=True)
    prompts = [build_messages(e["question"], hybrid_search(e["question"], ASK_PASSAGES, embedder))
               for e in entries]
    system = prompts[0][0]

    # Unload the model, so its cache is empty and the system prompt is counted in full.
    llm.client.generate(model=llm.model, keep_alive=0)
    system_prompt_tokens = prime(llm, system)["prompt_tokens"]
    # Unmeasured, so every measured run sees a warm model.
    run(llm, build_messages(WARMUP_QUESTION, hybrid_search(WARMUP_QUESTION, ASK_PASSAGES, embedder)))

    records = []
    for i, (entry, messages) in enumerate(zip(entries, prompts)):
        record = {"id": entry["id"], "order": list(mode_order(i))}
        for mode in mode_order(i):
            if mode == "normal":
                prime(llm, system)
                record[mode] = run(llm, messages)
            else:
                record[mode] = run(llm, bust(messages))
        records.append(record)
        print(f"  {entry['id']}: normal {record['normal']['prompt_eval_ms']} ms, "
              f"busted {record['busted']['prompt_eval_ms']} ms", file=sys.stderr, flush=True)

    summary = summarize(records)
    results = {"model": llm.model, "run_at": datetime.now().isoformat(timespec="seconds"),
               "questions": len(records), "system_prompt_tokens": system_prompt_tokens,
               "summary": summary, "records": records}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"prefix_cache_{date.today().isoformat()}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Prefix cache ({llm.model}), {len(records)} questions, prompt_eval_ms per mode\n")
    print(format_summary(summary, system_prompt_tokens))
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
