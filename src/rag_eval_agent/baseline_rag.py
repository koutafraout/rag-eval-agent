"""Step 5a: baseline RAG. One search with the raw question, the top chunks go into one prompt, one answer.

This is the comparison point for the agent in Step 6.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from rag_eval_agent.config import TOP_K
from rag_eval_agent.llm import make_llm
from rag_eval_agent.retrieval import SearchResult, search

# "/no_think" switches off Qwen3's long hidden reasoning, so answers come in seconds, not minutes.
SYSTEM_PROMPT = """You answer questions about engineering documents of the AX-200 aircraft.
Rules:
- Use only the sources given to you.
- After each fact, cite its document ID in square brackets, e.g. [NCR-001].
- If the sources do not contain the answer, reply exactly: I don't know.
- Be short: at most 3 sentences.
/no_think"""

DOC_ID_PATTERN = re.compile(r"\b(?:SPEC|TR|NCR|MR)-\d{3}\b")


@dataclass(frozen=True)
class RagAnswer:
    """An answer, the chunks it was based on and the document IDs it cites."""

    question: str
    answer: str
    retrieved: list[str]   # chunk IDs given to the model
    citations: list[str]   # document IDs cited in the answer


def format_sources(results: list[SearchResult]) -> str:
    """Put the chunks into the prompt, each with its ID, so the model can cite it."""
    return "\n\n".join(f"[{r.doc_id} | {r.section}]\n{r.text}" for r in results)


def cited_doc_ids(answer: str) -> list[str]:
    """Return the document IDs cited in an answer, in order, each once."""
    return list(dict.fromkeys(DOC_ID_PATTERN.findall(answer)))


def answer_question(question: str, k: int = TOP_K) -> RagAnswer:
    """Retrieve the top k chunks for the question and let the model answer from them."""
    results = search(question, k)
    messages = [SystemMessage(SYSTEM_PROMPT),
                HumanMessage(f"Sources:\n\n{format_sources(results)}\n\nQuestion: {question}")]
    answer = make_llm().invoke(messages).content.strip()
    return RagAnswer(question, answer, [r.chunk_id for r in results], cited_doc_ids(answer))
