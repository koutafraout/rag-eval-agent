"""Tests for the agent's tools (Step 5). They use the real registry and index, so build those first."""

import pytest

from rag_eval_agent.agent import lookup_part, search_documents
from rag_eval_agent.config import CHROMA_DIR, PARTS_REGISTRY_JSON

pytestmark = pytest.mark.skipif(not (CHROMA_DIR.exists() and PARTS_REGISTRY_JSON.exists()),
                                reason="run scripts/ingest.py and scripts/train_models.py first")


def test_lookup_part_returns_id_aliases_and_documents():
    out = lookup_part.invoke({"name": "hyd. pump valve #7"})
    assert out.startswith("HPV-7:") and "NCR-001" in out and "HPV-17" not in out


def test_lookup_part_unknown_name():
    assert lookup_part.invoke({"name": "wing spar"}) == "No part found for 'wing spar'."


def test_search_documents_with_filters_finds_the_corrective_action():
    out = search_documents.invoke({"query": "corrective action", "doc_type": "ncr", "part_id": "HPV-7"})
    assert "fluorocarbon" in out and "[NCR-001 |" in out


def test_search_documents_rejects_bad_arguments_with_a_helpful_message():
    assert "Call lookup_part first" in search_documents.invoke({"query": "x", "part_id": "HPV-99"})
    assert "Use one of" in search_documents.invoke({"query": "x", "doc_type": "manual"})
