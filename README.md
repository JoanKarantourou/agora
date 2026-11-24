# Agora

A philosophy companion that answers from original texts and cites its sources.

See [docs/plan.md](docs/plan.md) for the project plan.

## Ingesting books

Sources are listed in [data/sources.yaml](data/sources.yaml). To fetch, clean, chunk and store them:

```sh
cp .env.example .env            # then set real credentials
docker compose up -d --wait     # Postgres + pgvector on 127.0.0.1:5432
uv run alembic upgrade head     # create the schema
uv run python scripts/ingest.py
```

`ingest.py` runs four steps in order and stops at the first failure:

1. **download**: saves each text to `data/raw/<id>.txt` (skipped if already there)
2. **clean**: strips the Gutenberg header, licence and translator's introduction into `data/clean/<id>.txt`
3. **chunk**: splits the text into passages of up to 300 words in `data/chunks/<id>.jsonl`
4. **load**: replaces that source's rows in the `chunks` table

Re-running it is safe: each source's rows are replaced, not duplicated. Each step can also be run on its own, e.g. `uv run python scripts/chunk.py`.

## Asking questions

```sh
uv run uvicorn app.main:app     # chat page at http://127.0.0.1:8000/
```

`POST /ask` (and `/ask/stream`, which the chat page uses) answers from the 5 best passages and cites them as `[n]`. It retrieves with **hybrid search**: the top 20 vector results and the top 20 BM25 keyword results, merged with Reciprocal Rank Fusion (`app/hybrid_search.py`). Vector-only search (`app.search.search_chunks`) is still available: pass it as `search` to `answer_question()`, or call `GET /search`. The source scores shown with an answer are RRF scores, not cosine similarities. See [evals/README.md](evals/README.md) for how retrieval and answers are measured.
