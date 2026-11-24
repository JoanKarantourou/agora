"""Compare two faithfulness results files: headline numbers, trap questions, refused/answered flips.

Usage: uv run python evals/compare_faithfulness.py BEFORE.json AFTER.json
(e.g. evals/results/faithfulness_2026-11-19.json evals/results/faithfulness_hybrid_<date>.json)

"Answered" means an answerable question got a scored answer (not the not-found reply, not empty).
The trap questions are the unanswerable ones: the right outcome there is a refusal.
"""

import json
import sys
from pathlib import Path


def load(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # Files from before the --retrieval flag existed were all vector runs.
    data["label"] = data.get("label") or data.get("retrieval", "vector")
    data["by_id"] = {q["id"]: q for q in data["questions"]}
    return data


def answered(q: dict) -> bool:
    return not q["is_refusal"] and not q["is_empty"]


def trap_verdict(q: dict) -> str:
    return "refused" if q["refused"] else "ANSWERED (hallucinated)"


def expected_retrieved(q: dict) -> str:
    return "yes" if any(c in q["expected_chunk_ids"] for c in q["retrieved_chunk_ids"]) else "no"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    before, after = load(sys.argv[1]), load(sys.argv[2])
    b, a = before["summary"], after["summary"]
    n_answerable = sum(q["type"] != "unanswerable" for q in before["questions"])

    w = max(12, len(before["label"]) + 2, len(after["label"]) + 2)  # column width
    print(f"{'':<26}{before['label']:<{w}}{after['label']:<{w}}")
    rows = [
        ("answer rate", "answer_rate"),
        ("mean faithfulness", "mean_faithfulness"),
        ("citation accuracy", "citation_accuracy"),
        ("citation validity", "citation_validity_rate"),
        ("refusal rate (traps)", "refusal_rate_unanswerable"),
    ]
    for name, key in rows:
        print(f"{name:<26}{fmt(b[key]):<{w}}{fmt(a[key]):<{w}}")
    for t in ["quote", "paraphrase", "concept"]:
        print(f"  faithfulness {t:<11}{fmt(b['faithfulness_by_type'][t]):<{w}}"
              f"{fmt(a['faithfulness_by_type'][t]):<{w}}")
    print(f"{'answers scored':<26}{str(b['answers_scored']) + '/' + str(n_answerable):<{w}}{a['answers_scored']}/{n_answerable}")
    empties = [sum(q["is_empty"] for q in d["questions"]) for d in (before, after)]
    print(f"{'empty answers':<26}{empties[0]:<{w}}{empties[1]:<{w}}")
    print(f"{'citations checked':<26}{b['citations_checked']:<{w}}{a['citations_checked']:<{w}}")

    print("\nTrap questions (unanswerable; should refuse):")
    for qid, q in before["by_id"].items():
        if q["type"] != "unanswerable":
            continue
        qa = after["by_id"][qid]
        print(f"  {qid}  {before['label']}: {trap_verdict(q):<26} {after['label']}: {trap_verdict(qa)}")
        if not qa["refused"]:
            print(f"      {after['label']} answer: {qa['answer']}")

    flips = [
        (f"refused under {before['label']}, answered under {after['label']}", True),
        (f"answered under {before['label']}, refused under {after['label']}", False),
    ]
    for title, now_answered in flips:
        ids = [qid for qid, q in before["by_id"].items()
               if q["type"] != "unanswerable"
               and answered(q) != now_answered and answered(after["by_id"][qid]) == now_answered]
        print(f"\n{title}: {len(ids)}")
        for qid in ids:
            q, qa = before["by_id"][qid], after["by_id"][qid]
            faith = f"faithfulness {fmt(qa['faithfulness'])}" if now_answered else ""
            print(f"  {qid} [{q['type']}] expected chunk retrieved: "
                  f"{before['label']} {expected_retrieved(q)}, {after['label']} {expected_retrieved(qa)}"
                  f"  {faith}\n      {q['question']}")


if __name__ == "__main__":
    main()
