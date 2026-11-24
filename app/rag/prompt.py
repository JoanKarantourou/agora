"""The prompt that keeps answers grounded in the retrieved passages.

Edit the rules here; build_messages() is the only thing the endpoint calls.
"""

from app.search import SearchHit

NOT_FOUND = "I can't find that in the texts I have."

SYSTEM_PROMPT = f"""You answer questions about philosophical texts using numbered passages.

Rules:
- Answer ONLY from the numbered passages provided. Never use outside knowledge.
- Answer in full sentences that say what the passage says. Never reply with only a passage number,
  even when the question asks where or in which passage something is said.
- Cite every claim with its passage number in square brackets, placed at the end of the sentence
  it supports, just before the full stop.
- If the passages don't describe the specific event, reason or detail the question asks about,
  refuse with the reply below. Don't fill gaps with what you know, and don't build an answer
  from passages that are only on a related topic.
- If the passages don't contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise."""


def format_passage(n: int, hit: SearchHit) -> str:
    return f"[{n}] ({hit.work}, {hit.part}): {hit.text}"


def build_messages(question: str, passages: list[SearchHit]) -> list[dict[str, str]]:
    """Chat messages for the LLM: the rules, then the passages numbered from 1, then the question."""
    numbered = "\n\n".join(format_passage(n, hit) for n, hit in enumerate(passages, start=1))
    user = f"Passages:\n\n{numbered}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
