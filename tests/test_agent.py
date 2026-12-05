"""Tests for the agent (Step 5): tools and graph helpers. The LLM itself is checked by running scripts/demo.py."""

import pytest
from langchain_core.messages import AIMessage

from langchain_core.messages import HumanMessage
from langgraph.graph import END

from rag_eval_agent.agent import (NO_ANSWER, REPEAT_MESSAGE, build_graph, call_key, check_citations_node,
                                  chunk_ids_in, citations_ok, lookup_part, part_ids_in, route_after_agent,
                                  route_after_check, run_tool, search_documents, tool_calls_made, tools_node)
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
    assert route_after_agent({"messages": [AIMessage("The answer [TR-001].")]}) == "check_citations"


def test_tool_calls_made_is_readable():
    call = {"name": "lookup_part", "args": {"name": "HPV-7"}, "id": "1"}
    assert tool_calls_made([AIMessage("", tool_calls=[call])]) == ["lookup_part(name='HPV-7')"]


def test_graph_has_the_expected_nodes():
    assert set(build_graph().get_graph().nodes) == {"__start__", "agent", "tools", "check_citations", "__end__"}


def test_call_key_ignores_argument_order():
    a = {"name": "search_documents", "args": {"query": "x", "doc_type": "ncr"}}
    b = {"name": "search_documents", "args": {"doc_type": "ncr", "query": "x"}}
    assert call_key(a) == call_key(b)


def test_repeated_tool_call_is_not_run_again():
    call = {"name": "lookup_part", "args": {"name": "wing spar"}, "id": "1"}
    again = {**call, "id": "2"}
    state = {"messages": [AIMessage("", tool_calls=[call]), AIMessage("", tool_calls=[again])],
             "resolved_parts": [], "retrieved_chunks": []}
    assert tools_node(state)["messages"][0].content == REPEAT_MESSAGE


def test_citations_ok():
    retrieved = {"TR-001", "NCR-001"}
    assert citations_ok("Leak [TR-001].", ["TR-001"], retrieved)
    assert citations_ok("I don't know.", [], retrieved)
    assert not citations_ok("Leak at 4200 psi.", [], retrieved)            # no citation
    assert not citations_ok("Leak [TR-009].", ["TR-009"], retrieved)       # cites a document it never saw


def citation_state(answer: str, retried: bool) -> dict:
    return {"messages": [HumanMessage("q"), AIMessage(answer)], "retrieved_chunks": ["TR-001#result"],
            "retried": retried, "answer": ""}


def test_check_citations_accepts_a_backed_answer():
    update = check_citations_node(citation_state("It failed [TR-001].", retried=False))
    assert update == {"answer": "It failed [TR-001].", "citations": ["TR-001"]}


def test_check_citations_asks_once_then_says_i_dont_know():
    first = check_citations_node(citation_state("It failed [TR-009].", retried=False))
    assert first["retried"] and "cite" in first["messages"][0].content
    assert route_after_check({**citation_state("x", True), **first}) == "agent"
    second = check_citations_node(citation_state("It failed [TR-009].", retried=True))
    assert second == {"answer": NO_ANSWER, "citations": []}
    assert route_after_check(second) == END
