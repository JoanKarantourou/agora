# Phase 6 summary: Phase 5 baseline vs final

Golden set: 30 questions (26 answerable: 8 quote, 10 paraphrase, 8 concept; 4 unanswerable traps).
Answer model and judge: `qwen2.5:7b` (answers at temperature 0.1, judge at 0).

- **Baseline (Phase 5):** vector search (`BAAI/bge-base-en-v1.5`), original answer prompt.
  Files: `retrieval_2026-11-19.json`, `faithfulness_2026-11-19.json`.
- **Final (Phase 6):** hybrid search (RRF, k=60, of the top 20 vector + top 20 BM25), now the
  `/ask` default, plus the step 6 and step 7 prompt fixes.
  Files: `retrieval_hybrid_2026-11-19.json`, `faithfulness_hybrid-step7_2026-11-24.json`.

## Retrieval (top 5, 26 answerable questions)

| | n | hit@5 baseline | hit@5 final | recall@5 baseline | recall@5 final | MRR baseline | MRR final |
|---|---|---|---|---|---|---|---|
| **overall** | 26 | 0.500 | **0.615** | 0.362 | **0.417** | 0.293 | **0.354** |
| quote | 8 | 0.375 | 0.875 | 0.375 | 0.813 | 0.375 | 0.629 |
| paraphrase | 10 | 0.800 | 0.500 | 0.583 | 0.283 | 0.403 | 0.258 |
| concept | 8 | 0.250 | 0.500 | 0.073 | 0.188 | 0.073 | 0.198 |

Hybrid wins overall, mostly on quote questions, where exact wording suits BM25. It loses on
paraphrase questions, where vector search alone was stronger.

## Answers (full `/ask` pipeline)

| | baseline | final |
|---|---|---|
| Answer rate (answerable answered) | 16/26 = 0.615 | **21/26 = 0.808** |
| Mean faithfulness | 0.922 | 0.917 |
|   quote | 1.000 | 0.938 |
|   paraphrase | 1.000 | 1.000 |
|   concept | 0.750 | 0.821 |
| Citation accuracy | 23/28 = 0.821 | **29/32 = 0.906** |
| Traps refused | 3/4 (q28 hallucinated) | **4/4** (and 3/3 repeat runs each) |
| Empty (citation-only) answers | 0 | 0 (4 appeared after the switch to hybrid; fixed in step 6) |

Mean faithfulness is averaged over the answered questions only, so the final figure covers 5 more
answers than the baseline one.

## Tried and rejected

- **Reranker `BAAI/bge-reranker-base`** over the pooled top 20 vector + top 20 BM25: hit@5 0.462,
  below hybrid (0.615) and even vector alone (0.500). Rejected (758e349).
- **Reranker `BAAI/bge-reranker-v2-m3`**, same pool: hit@5 0.577, recall@5 0.426, MRR 0.358, still
  below hybrid on hit@5. Not worth the extra model. Rejected (95b9688).

## Known gaps

- **Uncited claims:** 5 claims in the final run have no `[n]` (q04, q15, q25). The model puts one
  marker at the end of a multi-sentence answer instead of citing each sentence.
- **No empty-answer check in `/ask/stream`:** only `answer_question` (`POST /ask`) turns a
  citation-only reply into a refusal. The streaming endpoint, which the chat page uses, sends
  tokens as they arrive and relies on the prompt alone.
- **Judge = answer model:** the same 7B model writes and judges the answers, so it may go easy on
  its own mistakes. In step 6 it scored a copied placeholder answer ("First claim [1]. Second
  claim [1].") as fully faithful.
