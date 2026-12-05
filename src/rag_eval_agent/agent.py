"""Step 5: the LangGraph agent. This part: the two tools the model can call.

A tool is a plain Python function. The model only writes the tool name and arguments; our code runs it and
sends the result back as text. The docstring is the instruction manual the model reads.
"""

from __future__ import annotations

from langchain_core.tools import tool

from rag_eval_agent.config import TOP_K
from rag_eval_agent.entity_resolution import load_registry, resolve_part
from rag_eval_agent.retrieval import format_sources, search
from rag_eval_agent.synthetic_docs import DOC_TYPES


@tool
def lookup_part(name: str) -> str:
    """Find which part a name refers to. Call it for every part name in the question, in any spelling
    (e.g. 'HPV 07', 'hyd. pump valve #7', 'hydraulic pump valve'). Returns part IDs, their other names
    and the documents about each part. A name without a number can match several parts."""
    registry = load_registry()
    part_ids = resolve_part(name, registry)
    if not part_ids:
        return f"No part found for '{name}'."
    return "\n".join(f"{p}: also written as {', '.join(registry[p]['aliases'])}; "
                     f"documents: {', '.join(registry[p]['doc_ids'])}" for p in part_ids)


@tool
def search_documents(query: str, doc_type: str | None = None, part_id: str | None = None) -> str:
    """Search the documents by meaning. Optional filters: doc_type, one of 'specification', 'test_report',
    'ncr' (non-conformance report: root cause and corrective action), 'maintenance_report'; and part_id,
    a part ID from lookup_part such as 'HPV-7'. Returns text chunks labelled [DOCUMENT-ID | section]."""
    if doc_type and doc_type not in DOC_TYPES:
        return f"Error: unknown doc_type '{doc_type}'. Use one of: {', '.join(DOC_TYPES)}."
    registry = load_registry()
    if part_id and part_id not in registry:
        return f"Error: unknown part_id '{part_id}'. Call lookup_part first to get a valid part ID."
    doc_ids = registry[part_id]["doc_ids"] if part_id else None
    results = search(query, TOP_K, doc_type, doc_ids)
    return format_sources(results) if results else "No matching documents found."


TOOLS = [lookup_part, search_documents]
