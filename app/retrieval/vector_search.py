"""Exact top-k search over in-memory vectors."""

from collections.abc import Iterable
from dataclasses import dataclass

from app.retrieval.vector_math import Vector, cosine_similarity


@dataclass(frozen=True)
class VectorEntry:
    entry_id: str
    embedding: Vector


@dataclass(frozen=True)
class SearchResult:
    entry_id: str
    score: float


def search_top_k(query: Vector, entries: Iterable[VectorEntry], k: int) -> list[SearchResult]:
    """Return up to k results by descending cosine score, in input order for ties.

    Entry IDs are nonblank, case-sensitive strings unique within the search.
    TypeError signals a wrong type for k, an entry, an ID, or a vector component.
    ValueError signals nonpositive k, blank or duplicate IDs, or invalid vector
    values or dimensions. The query must be valid even when entries is empty.

    With N entries, dimension d, and k requested results, scoring takes
    O((N + 1) * d) time, sorting O(N log N), and slicing O(min(k, N)).
    Auxiliary space is O(N) for the scores, seen IDs, and sorting.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer, excluding bool.")
    if k <= 0:
        raise ValueError("k must be positive.")

    seen_ids: set[str] = set()
    results: list[SearchResult] = []
    for entry in entries:
        if not isinstance(entry, VectorEntry):
            raise TypeError("Each search entry must be a VectorEntry.")
        entry_id = entry.entry_id
        if not isinstance(entry_id, str):
            raise TypeError("Entry IDs must be strings.")
        if not entry_id or entry_id.isspace():
            raise ValueError("Entry IDs must not be blank.")
        if entry_id in seen_ids:
            raise ValueError("Duplicate entry ID.")
        seen_ids.add(entry_id)
        score = cosine_similarity(query, entry.embedding)
        results.append(SearchResult(entry_id, score))

    if not results:
        # Reuse cosine's nonzero and finite checks when there is no entry to score.
        cosine_similarity(query, query)
        return []

    results.sort(key=lambda result: result.score, reverse=True)
    return results[:k]
