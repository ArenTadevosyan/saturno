from __future__ import annotations

from .search import search
from .storage import BrainStore
from .tokenizer import meaningful_tokens


def answer_question(question: str, store: BrainStore) -> str:
    results = search(store, question, limit=5)
    if not results:
        return "I do not have enough local data to answer this yet."

    lines = ["Answer from local data:"]
    for idx, result in enumerate(results, start=1):
        lines.append(f"{idx}. {result.title} ({result.path})")
        lines.append(f"   score={result.score:.3f}")
        lines.append(f"   {result.snippet}")
    return "\n".join(lines)


def explain_terms(text: str, store: BrainStore) -> str:
    terms = meaningful_tokens(text)
    if not terms:
        return "No terms found."
    lines = ["Related local terms:"]
    for term in terms[:8]:
        related = store.related_terms(term, limit=8)
        if related:
            joined = ", ".join(f"{word}:{weight}" for word, weight in related)
            lines.append(f"{term} -> {joined}")
    return "\n".join(lines) if len(lines) > 1 else "No related terms found."
