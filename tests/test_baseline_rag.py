"""Tests for the baseline RAG helpers (Step 5a). The LLM call itself is checked by running scripts/demo.py."""

from rag_eval_agent.baseline_rag import cited_doc_ids


def test_cited_doc_ids_in_order_without_duplicates():
    answer = "The test failed [TR-001]. The seal was changed [NCR-001, TR-001]."
    assert cited_doc_ids(answer) == ["TR-001", "NCR-001"]


def test_ids_in_running_text_are_not_citations():
    assert cited_doc_ids("The fix was verified by TR-002 [NCR-001].") == ["NCR-001"]


def test_cited_doc_ids_ignores_other_ids():
    assert cited_doc_ids("Aircraft [AX-200], serial [SN-12345], part [HPV-7].") == []

