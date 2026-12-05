"""Tests for the baseline RAG helpers (Step 5a). The LLM call itself is checked by running scripts/demo.py."""

from rag_eval_agent.baseline_rag import cited_doc_ids, format_sources
from rag_eval_agent.retrieval import SearchResult


def test_cited_doc_ids_in_order_without_duplicates():
    answer = "The test failed [TR-001]. The seal was changed [NCR-001], verified by TR-002 [TR-001]."
    assert cited_doc_ids(answer) == ["TR-001", "NCR-001", "TR-002"]


def test_cited_doc_ids_ignores_other_ids():
    assert cited_doc_ids("Aircraft AX-200, serial SN-12345, part HPV-7.") == []


def test_format_sources_labels_each_chunk():
    results = [SearchResult("TR-001#result", "TR-001", "Result", "FAIL", 0.8)]
    assert format_sources(results) == "[TR-001 | Result]\nFAIL"
