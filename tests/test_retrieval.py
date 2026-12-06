"""Tests for the Chroma search (Step 3)."""

import pandas as pd
import pytest

from rag_eval_agent.config import CHROMA_DIR, GROUND_TRUTH_CSV
from rag_eval_agent.retrieval import SearchResult, build_where, format_sources, search, to_results

needs_index = pytest.mark.skipif(not CHROMA_DIR.exists(), reason="run scripts/ingest.py first")


def test_to_results_turns_distance_into_score():
    raw = {"ids": [["TR-001#result"]], "metadatas": [[{"doc_id": "TR-001", "section": "Result"}]],
           "documents": [["FAIL"]], "distances": [[0.25]]}
    assert to_results(raw) == [SearchResult("TR-001#result", "TR-001", "Result", "FAIL", 0.75)]


@needs_index
def test_pump_valve_test_finds_pump_valve_test_reports():
    part_of = pd.read_csv(GROUND_TRUTH_CSV).set_index("doc_id")["part_id"].to_dict()
    top3 = search("pump valve test", k=3)
    assert all(r.doc_id.startswith("TR-") for r in top3)
    assert all(part_of[r.doc_id] in {"P01", "P02"} for r in top3)   # HPV-7 and HPV-17


@needs_index
def test_doc_type_filter():
    assert all(r.doc_id.startswith("NCR-") for r in search("corrective action", doc_type="ncr"))


def test_build_where():
    assert build_where() is None
    assert build_where(doc_type="ncr") == {"doc_type": "ncr"}
    assert build_where("ncr", ["NCR-001"]) == {"$and": [{"doc_type": "ncr"}, {"doc_id": {"$in": ["NCR-001"]}}]}


def test_format_sources_labels_each_chunk():
    results = [SearchResult("TR-001#result", "TR-001", "Result", "FAIL", 0.8)]
    assert format_sources(results) == "[TR-001 | Result]\nFAIL"


@needs_index
def test_search_within_documents():
    results = search("corrective action", doc_ids=["NCR-001"])
    assert results and all(r.doc_id == "NCR-001" for r in results)
