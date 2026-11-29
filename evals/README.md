# Evals

`golden_set.jsonl` holds 30 retrieval test questions about Plato's *Apology*, one JSON object per line: `id`, `question`, `type`, `expected_chunk_ids` (the `chunks.chunk_id` values that answer it) and `answer_notes` (what a correct answer should say).
Types: `quote` (8) asks for a famous line worded loosely; `paraphrase` (10) states an idea in words the text doesn't use; `concept` (8) is a broader question whose answer may span several chunks.
`unanswerable` (4) asks about things the *Apology* doesn't cover, so `expected_chunk_ids` is `[]` and the right response is a refusal.
The labels refer to the chunk ids currently in the database; if the chunker changes and the ids shift, re-check them.
Run retrieval scoring with `uv run python evals/run_retrieval.py [--mode vector|keyword|hybrid|rerank]` (needs Postgres with embedded chunks); results go to `evals/results/retrieval_<mode>_<date>.json`, and `evals/compare_retrieval.py A.json B.json [C.json ...]` compares runs.
Run faithfulness scoring with `uv run python evals/run_faithfulness.py [--retrieval hybrid|vector] [--label NAME]` (needs Postgres and Ollama; the local model judges its own answers; hybrid, the `/ask` default, unless told otherwise); results go to `evals/results/faithfulness_<retrieval>_<date>.json`, and `evals/compare_faithfulness.py BEFORE.json AFTER.json` compares two runs. The Phase 5 baseline, `faithfulness_2026-11-19.json`, used vector retrieval.

## Latency

Measure how long `/ask/stream` takes on the real, running server, stage by stage. Start the server first (`uv run uvicorn app.main:app`, with Postgres and Ollama up), then run:

```
uv run python evals/run_latency.py --label NAME [--url http://127.0.0.1:8000]
```

It sends one warm-up question, recorded as `cold` and left out of the stats, then every golden-set question one at a time, and reads the timings from each `done` event. For `first_token_ms`, `total_ms`, `search_ms`, every stage timing and the two token counts, it prints p50, p95 and max. Nulls are skipped and counted. Percentiles interpolate linearly, like numpy's default. With 30 questions, p95 sits between the two slowest, so treat it as rough. Raw per-question timings and the summary go to `evals/results/latency_<label>_<date>.json`. Each record also has `client_total_ms`, the time seen from the client including HTTP overhead.

## Prefix cache

Measure how much Ollama's prompt-prefix cache saves on prompt evaluation (needs Postgres and Ollama, not the server):

```
uv run python evals/run_prefix_cache.py
```

Each golden-set question's prompt is built as `/ask` builds it and run through `OllamaLLM` twice: `normal`, and `busted`, with a unique random line at the start of the system prompt so no prefix can be reused. Ollama only caches the previous prompt, so each normal run is preceded by an unmeasured system-prompt-only call. The mode order alternates per question. It prints p50/p95 of `prompt_eval_ms` per mode and the system prompt's size in tokens; results go to `evals/results/prefix_cache_<date>.json`.
