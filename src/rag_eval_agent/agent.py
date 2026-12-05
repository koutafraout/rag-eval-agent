"""Step 5: the LangGraph agent: two tools, and a graph that lets the model call them in a loop.

Graph:  START -> agent <-> tools -> finalize -> END
- agent:    the model reads the conversation and either asks for tools or writes the answer
- tools:    our code runs the requested tools and adds their results to the conversation
- finalize: takes the last model message as the answer and extracts the cited document IDs
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from rag_eval_agent.baseline_rag import cited_doc_ids
from rag_eval_agent.config import TOP_K
from rag_eval_agent.entity_resolution import load_registry, resolve_part
from rag_eval_agent.ingest import slug
from rag_eval_agent.llm import make_llm
from rag_eval_agent.retrieval import format_sources, search
from rag_eval_agent.synthetic_docs import DOC_TYPES

# Context engineering: short rules, and a recipe for using the tools.
SYSTEM_PROMPT = """You answer questions about engineering documents of the AX-200 aircraft, using two tools.
How to work:
1. For every part named in the question, call lookup_part first.
2. Then call search_documents with a short query and filters: part_id from lookup_part, and doc_type
   ('test_report' for test results, 'ncr' for root causes and corrective actions).
3. If facts are still missing, search again. A question can need several documents.
Rules for the answer:
- Use only facts from the tool results.
- After each fact, cite its document ID in square brackets, e.g. [NCR-001].
- If the tool results do not contain the answer, reply exactly: I don't know.
- Be short: at most 3 sentences.
/no_think"""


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

TOOLS_BY_NAME = {t.name: t for t in TOOLS}

PART_LINE = re.compile(r"^([A-Z]{3}-\d{1,2}):", re.MULTILINE)                      # "HPV-7: also written as ..."
CHUNK_LABEL = re.compile(r"^\[((?:SPEC|TR|NCR|MR)-\d{3}) \| ([^\]]+)\]", re.MULTILINE)  # "[NCR-001 | Root cause]"


class AgentState(TypedDict):
    """Everything the graph knows. Each node returns only the fields it changes."""

    question: str
    messages: Annotated[list[AnyMessage], add_messages]   # add_messages: new messages are appended, not replaced
    resolved_parts: list[str]                             # part IDs found by lookup_part
    retrieved_chunks: list[str]                           # chunk IDs returned by search_documents
    answer: str
    citations: list[str]
    steps: int                                            # how many times the model was called


@dataclass(frozen=True)
class AgentAnswer:
    """The agent's answer plus what it did to get there."""

    question: str
    answer: str
    retrieved: list[str]
    citations: list[str]
    tool_calls: list[str]
    steps: int


def unique(items: list[str]) -> list[str]:
    """Remove duplicates, keep the order."""
    return list(dict.fromkeys(items))


def part_ids_in(lookup_output: str) -> list[str]:
    """Read the part IDs out of a lookup_part result."""
    return PART_LINE.findall(lookup_output)


def chunk_ids_in(search_output: str) -> list[str]:
    """Read the chunk IDs out of a search_documents result: '[NCR-001 | Root cause]' -> 'NCR-001#root-cause'."""
    return [f"{doc_id}#{slug(section)}" for doc_id, section in CHUNK_LABEL.findall(search_output)]


def run_tool(name: str, args: dict) -> str:
    """Run one tool; any error becomes a message for the model instead of a crash."""
    if name not in TOOLS_BY_NAME:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOLS_BY_NAME)}."
    try:
        return TOOLS_BY_NAME[name].invoke(args)
    except Exception as error:   # e.g. missing or wrongly typed arguments
        return f"Error: {name} failed with {type(error).__name__}: {error}"


def agent_node(state: AgentState) -> dict:
    """The model sees the rules and the conversation so far, and asks for tools or answers."""
    llm = make_llm().bind_tools(TOOLS)
    response = llm.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [response], "steps": state["steps"] + 1}


def tools_node(state: AgentState) -> dict:
    """Run every tool the model asked for and record which parts and chunks were found."""
    messages, parts, chunks = [], [], []
    for call in state["messages"][-1].tool_calls:
        output = run_tool(call["name"], call["args"])
        messages.append(ToolMessage(output, tool_call_id=call["id"]))
        if call["name"] == "lookup_part":
            parts += part_ids_in(output)
        if call["name"] == "search_documents":
            chunks += chunk_ids_in(output)
    return {"messages": messages,
            "resolved_parts": unique(state["resolved_parts"] + parts),
            "retrieved_chunks": unique(state["retrieved_chunks"] + chunks)}


def finalize_node(state: AgentState) -> dict:
    """Take the model's last message as the answer and find the document IDs it cites."""
    answer = state["messages"][-1].content.strip()
    return {"answer": answer, "citations": cited_doc_ids(answer)}


def route_after_agent(state: AgentState) -> str:
    """Conditional edge: if the model asked for tools, run them; otherwise finish."""
    return "tools" if state["messages"][-1].tool_calls else "finalize"


def build_graph():
    """Wire the nodes together and compile the graph into a runnable app."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "finalize"])
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile()


def tool_calls_made(messages: list[AnyMessage]) -> list[str]:
    """List the tool calls in a conversation in readable form, e.g. lookup_part(name='HPV-7')."""
    return [f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items())})"
            for m in messages for c in getattr(m, "tool_calls", [])]


def run_agent(question: str) -> AgentAnswer:
    """Answer one question with the agent."""
    start = {"question": question, "messages": [HumanMessage(question)], "resolved_parts": [],
             "retrieved_chunks": [], "answer": "", "citations": [], "steps": 0}
    final = build_graph().invoke(start)
    return AgentAnswer(question, final["answer"], final["retrieved_chunks"], final["citations"],
                       tool_calls_made(final["messages"]), final["steps"])
