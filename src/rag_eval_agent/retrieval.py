"""Search the Chroma index by meaning, optionally filtered by document type and by documents (Steps 3 and 5)."""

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


def build_where(doc_type: str | None = None, doc_ids: list[str] | None = None) -> dict | None:
    """Build a Chroma metadata filter; several conditions are combined with $and."""
    conditions = []
    if doc_type:
        conditions.append({"doc_type": doc_type})
    if doc_ids:
        conditions.append({"doc_id": {"$in": doc_ids}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def search(query: str, k: int = TOP_K, doc_type: str | None = None,
           doc_ids: list[str] | None = None) -> list[SearchResult]:
    """Return the k chunks closest in meaning to the query, best first, within the filters."""
    raw = get_collection().query(query_texts=[query], n_results=k, where=build_where(doc_type, doc_ids))
    return to_results(raw)


def format_sources(results: list[SearchResult]) -> str:
    """Put chunks into a prompt, each labelled with its document ID and section, so the model can cite it."""
    return "\n\n".join(f"[{r.doc_id} | {r.section}]\n{r.text}" for r in results)
