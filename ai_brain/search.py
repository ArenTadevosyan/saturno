from __future__ import annotations

import math
from dataclasses import dataclass

from .storage import BrainStore
from .tokenizer import meaningful_tokens


@dataclass(frozen=True)
class SearchResult:
    doc_id: int
    path: str
    title: str
    score: float
    snippet: str


def _snippet(text: str, terms: list[str], width: int = 360) -> str:
    lower = text.lower()
    positions = [lower.find(term) for term in terms if lower.find(term) >= 0]
    start = max(min(positions) - width // 3, 0) if positions else 0
    snippet = text[start : start + width].replace("\n", " ").strip()
    if start > 0:
        snippet = "..." + snippet
    if start + width < len(text):
        snippet += "..."
    return snippet


def search(store: BrainStore, query: str, limit: int = 5) -> list[SearchResult]:
    terms = meaningful_tokens(query)
    if not terms:
        return []

    total_docs = max(store.document_count(), 1)
    idf = {
        term: math.log((total_docs + 1) / (store.document_frequency(term) + 1)) + 1.0
        for term in set(terms)
    }
    scores: dict[int, float] = {}
    docs: dict[int, tuple[str, str, str]] = {}

    for row in store.term_rows(terms):
        doc_id = int(row["id"])
        scores[doc_id] = scores.get(doc_id, 0.0) + float(row["count"]) * idf[row["term"]]
        docs[doc_id] = (row["path"], row["title"], row["text"])

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        SearchResult(doc_id, docs[doc_id][0], docs[doc_id][1], score, _snippet(docs[doc_id][2], terms))
        for doc_id, score in ranked
    ]
