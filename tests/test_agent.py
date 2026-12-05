"""Tests for the agent (Step 5): tools and graph helpers. The LLM itself is checked by running scripts/demo.py."""

import pytest
from langchain_core.messages import AIMessage

from rag_eval_agent.agent import (build_graph, chunk_ids_in, lookup_part, part_ids_in, route_after_agent, run_tool,
                                  search_documents, tool_calls_made)
from rag_eval_agent.config import CHROMA_DIR, PARTS_REGISTRY_JSON

needs_data = pytest.mark.skipif(not (CHROMA_DIR.exists() and PARTS_REGISTRY_JSON.exists()),
                                reason="run scripts/ingest.py and scripts/train_models.py first")


@needs_data
def test_lookup_part_returns_id_aliases_and_documents():
    out = lookup_part.invoke({"name": "hyd. pump valve #7"})
    assert out.startswith("HPV-7:") and "NCR-001" in out and "HPV-17" not in out


@needs_data
def test_lookup_part_unknown_name():
    assert lookup_part.invoke({"name": "wing spar"}) == "No part found for 'wing spar'."


@needs_data
def test_search_documents_with_filters_finds_the_corrective_action():
    out = search_documents.invoke({"query": "corrective action", "doc_type": "ncr", "part_id": "HPV-7"})
    assert "fluorocarbon" in out and "[NCR-001 |" in out


@needs_data
def test_search_documents_rejects_bad_arguments_with_a_helpful_message():
    assert "Call lookup_part first" in search_documents.invoke({"query": "x", "part_id": "HPV-99"})
    assert "Use one of" in search_documents.invoke({"query": "x", "doc_type": "manual"})


def test_part_ids_in_lookup_output():
    out = "HPV-17: also written as HPV 17; documents: TR-003\nHPV-7: also written as HPV 07; documents: TR-001"
    assert part_ids_in(out) == ["HPV-17", "HPV-7"]


def test_chunk_ids_in_search_output():
    out = "[NCR-001 | Root cause]\nNon-Conformance Report NCR-001 ...\n\n[TR-001 | Result]\nFAIL"
    assert chunk_ids_in(out) == ["NCR-001#root-cause", "TR-001#result"]


def test_run_tool_turns_errors_into_messages():
    assert run_tool("delete_everything", {}).startswith("Error: unknown tool")
    assert run_tool("search_documents", {}).startswith("Error: search_documents failed")   # missing 'query'


def test_route_after_agent():
    call = {"name": "lookup_part", "args": {"name": "HPV-7"}, "id": "1"}
    assert route_after_agent({"messages": [AIMessage("", tool_calls=[call])]}) == "tools"
    assert route_after_agent({"messages": [AIMessage("The answer [TR-001].")]}) == "finalize"


def test_tool_calls_made_is_readable():
    call = {"name": "lookup_part", "args": {"name": "HPV-7"}, "id": "1"}
    assert tool_calls_made([AIMessage("", tool_calls=[call])]) == ["lookup_part(name='HPV-7')"]


def test_graph_has_the_expected_nodes():
    assert set(build_graph().get_graph().nodes) == {"__start__", "agent", "tools", "finalize", "__end__"}
