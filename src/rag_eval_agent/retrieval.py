"""Step 3: search the Chroma index by meaning, optionally filtered by document type."""

from __future__ import annotations

from dataclasses import dataclass

from rag_eval_agent.config import TOP_K
from rag_eval_agent.ingest import get_collection


@dataclass(frozen=True)
class SearchResult:
    """One chunk found by a search, with its similarity score (1 = same meaning)."""

    chunk_id: str
    doc_id: str
    section: str
    text: str
    score: float


def to_results(raw: dict) -> list[SearchResult]:
    """Turn Chroma's raw query output (lists of lists, one per query) into SearchResults."""
    return [
        SearchResult(chunk_id, meta["doc_id"], meta["section"], text, round(1 - distance, 3))
        for chunk_id, meta, text, distance in zip(raw["ids"][0], raw["metadatas"][0],
                                                  raw["documents"][0], raw["distances"][0])
    ]


def search(query: str, k: int = TOP_K, doc_type: str | None = None) -> list[SearchResult]:
    """Return the k chunks closest in meaning to the query, best first."""
    where = {"doc_type": doc_type} if doc_type else None
    raw = get_collection().query(query_texts=[query], n_results=k, where=where)
    return to_results(raw)
