"""Step 6: evaluation. Run the baseline and the agent on the eval set as LangFuse experiments and score them.

Rule-based scores (no LLM): was the right document retrieved, are the citations right, "I don't know", latency.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from rag_eval_agent.config import EVAL_RUNS_DIR, LANGFUSE_DATASET

CATEGORIES = ("fact", "multi_doc", "alias", "no_answer")
SYSTEMS = ("baseline", "agent")


@dataclass(frozen=True)
class EvalItem:
    """One test question with the expert's answer and the documents that contain the answer."""

    id: str
    category: str
    question: str
    expert_answer: str
    expected_doc_ids: list[str]


def load_eval_set(path: Path) -> list[EvalItem]:
    """Read the eval set: one JSON object per line."""
    return [EvalItem(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


# --- rule-based metrics (pure functions) ---

def docs_of(chunk_ids: list[str]) -> list[str]:
    """Turn chunk IDs into document IDs: 'NCR-001#root-cause' -> 'NCR-001'."""
    return list(dict.fromkeys(c.split("#")[0] for c in chunk_ids))


def is_abstention(answer: str) -> bool:
    """True if the system said it doesn't know."""
    return answer.strip().lower().startswith("i don't know")


def rule_scores(output: dict, expected_doc_ids: list[str], category: str) -> dict[str, float]:
    """Score one answer without an LLM. Retrieval and citation scores only exist for answerable questions."""
    abstained = is_abstention(output["answer"])
    scores = {"latency_s": output["latency_s"], "abstained": float(abstained)}
    if category == "no_answer":
        scores["correct_abstention"] = float(abstained)
        return scores
    retrieved, expected, cited = set(output["retrieved_docs"]), set(expected_doc_ids), set(output["citations"])
    scores["retrieval_hit"] = float(bool(retrieved & expected))                 # at least one right document found
    scores["retrieval_recall"] = round(len(retrieved & expected) / len(expected), 3)   # share of right documents found
    scores["citation_correct"] = float(bool(cited) and cited <= expected)       # cites only right documents
    return scores


# --- running the systems as LangFuse experiments ---

def answer_with(system: str, question: str) -> dict:
    """Ask one system a question; return its answer, citations, retrieved documents and latency."""
    from rag_eval_agent.agent import run_agent              # imported here: loading the models is slow
    from rag_eval_agent.baseline_rag import answer_question
    start = time.perf_counter()
    result = run_agent(question) if system == "agent" else answer_question(question)
    return {"answer": result.answer, "citations": result.citations, "retrieved_docs": docs_of(result.retrieved),
            "latency_s": round(time.perf_counter() - start, 2)}


def upload_dataset(items: list[EvalItem]) -> None:
    """Create the LangFuse dataset (if needed) and upsert every question as a dataset item."""
    from langfuse import get_client
    client = get_client()
    try:
        client.get_dataset(LANGFUSE_DATASET)
    except Exception:
        client.create_dataset(name=LANGFUSE_DATASET, description="AX-200 questions with expert answers")
    for item in items:
        client.create_dataset_item(
            dataset_name=LANGFUSE_DATASET, id=f"{LANGFUSE_DATASET}-{item.id}",
            input={"question": item.question},
            expected_output={"answer": item.expert_answer, "doc_ids": item.expected_doc_ids},
            metadata={"id": item.id, "category": item.category})


def rule_evaluator(*, input, output, expected_output, metadata, **kwargs):
    """LangFuse evaluator: attach the rule-based scores to each item's trace."""
    from langfuse import Evaluation
    scores = rule_scores(output, expected_output["doc_ids"], metadata["category"])
    return [Evaluation(name=name, value=value) for name, value in scores.items()]


def run_experiment(system: str, limit: int | None = None) -> list[dict]:
    """Run one system on the LangFuse dataset, one question at a time; return and save each item's result."""
    from langfuse import get_client
    client = get_client()
    items = client.get_dataset(LANGFUSE_DATASET).items
    items = sorted(items, key=lambda i: i.metadata["id"])[:limit]
    result = client.run_experiment(
        name=system, run_name=f"{system} {time.strftime('%Y-%m-%d %H:%M')}", data=items,
        task=lambda *, item, **kwargs: answer_with(system, item.input["question"]),
        evaluators=[rule_evaluator], max_concurrency=1)   # one at a time: a fair latency on one local GPU
    rows = [{"id": r.item.metadata["id"], "category": r.item.metadata["category"],
             "question": r.item.input["question"], **r.output,
             "scores": {e.name: e.value for e in r.evaluations}, "trace_id": r.trace_id}
            for r in result.item_results]
    client.flush()
    save_rows(rows, EVAL_RUNS_DIR / f"{system}.jsonl")
    return rows


def save_rows(rows: list[dict], path: Path) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def load_rows(path: Path) -> list[dict]:
    """Read rows written by save_rows."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
