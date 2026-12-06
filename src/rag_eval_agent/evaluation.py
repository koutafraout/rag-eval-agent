"""Step 6: evaluation. Run the baseline and the agent on the eval set as LangFuse experiments and score them.

Rule-based scores (no LLM): was the right document retrieved, are the citations right, "I don't know", latency.
LLM judge: grades each answer against the expert answer on a 1-5 scale.
Agreement: how well the judge's grades match the expert's own grades (before we trust the judge).
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from rag_eval_agent.config import EVAL_RUNS_DIR, JUDGE_PASS_SCORE, LANGFUSE_DATASET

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
    """True if the system says it doesn't know, anywhere in the answer ("... not in the sources. I don't know.")."""
    return "i don't know" in answer.lower()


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


# --- LLM judge ---

JUDGE_PROMPT = """You grade an answer to a question about aircraft engineering documents.
Compare the ANSWER with the EXPERT ANSWER, which is correct. Ignore wording, style and citations in brackets.

Score:
5 = all facts of the expert answer are there, nothing wrong
4 = the main facts are right; a minor detail is missing
3 = partly right; an important fact is missing
2 = mostly wrong or missing the point
1 = wrong

QUESTION: {question}
EXPERT ANSWER: {expert}
ANSWER: {answer}

Reply with JSON only: {{"score": <1-5>, "reason": "<one short sentence>"}}
/no_think"""


def parse_judgement(text: str) -> tuple[int, str]:
    """Read the judge's reply; fall back to the first digit 1-5 if the JSON is broken. Raises if no score."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return int(data["score"]), str(data.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            pass
    digit = re.search(r"\b[1-5]\b", text)
    if not digit:
        raise ValueError(f"No score in judge reply: {text!r}")
    return int(digit.group()), text.strip()


def abstention_score(expert: str, answer: str) -> tuple[int, str] | None:
    """Grade the "I don't know" cases by rule (the small judge model mixes them up); None if neither abstains."""
    expert_abstains, answer_abstains = is_abstention(expert), is_abstention(answer)
    if expert_abstains and answer_abstains:
        return 5, "Rule: both say I don't know."
    if expert_abstains:
        return 1, "Rule: gives an answer although the documents contain none."
    if answer_abstains:
        return 1, "Rule: says I don't know although the documents contain the answer."
    return None


def judge_answer(question: str, expert: str, answer: str) -> tuple[int, str]:
    """Grade one answer from 1 to 5: "I don't know" cases by rule, everything else by the LLM judge."""
    from rag_eval_agent.llm import make_llm
    ruled = abstention_score(expert, answer)
    if ruled:
        return ruled
    prompt = JUDGE_PROMPT.format(question=question, expert=expert, answer=answer)
    return parse_judgement(make_llm().invoke(prompt).content)


def judge_run(system: str, items: list[EvalItem]) -> list[dict]:
    """Grade every saved answer of one system, store the grade in the file and as a score in LangFuse."""
    from langfuse import get_client
    client = get_client()
    expert = {item.id: item.expert_answer for item in items}
    path = EVAL_RUNS_DIR / f"{system}.jsonl"
    rows = load_rows(path)
    for row in rows:
        score, reason = judge_answer(row["question"], expert[row["id"]], row["answer"])
        row["judge_score"], row["judge_reason"] = score, reason
        row["scores"]["judge_score"] = float(score)
        row["scores"]["answer_correct"] = float(score >= JUDGE_PASS_SCORE)
        client.create_score(trace_id=row["trace_id"], name="judge_score", value=float(score), comment=reason)
        client.create_score(trace_id=row["trace_id"], name="answer_correct", value=float(score >= JUDGE_PASS_SCORE))
    client.flush()
    save_rows(rows, path)
    return rows


# --- judge vs. expert agreement ---

def pick_answers_to_rate(rows_by_system: dict[str, list[dict]], seed: int) -> list[dict]:
    """One answer per question from a randomly chosen system, in random order, so the expert rates blind."""
    rng = random.Random(seed)
    by_id = {system: {row["id"]: row for row in rows} for system, rows in rows_by_system.items()}
    ids = sorted(next(iter(by_id.values())))
    picked = [{"id": i, "system": rng.choice(sorted(by_id)), "expert_score": ""} for i in ids]
    rng.shuffle(picked)
    return picked


def agreement(expert: list[int], judge: list[int], pass_score: int = JUDGE_PASS_SCORE) -> dict[str, float]:
    """Compare two raters on the same answers: exact match, pass/fail match, kappas and rank correlation."""
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score
    expert_pass = [score >= pass_score for score in expert]
    judge_pass = [score >= pass_score for score in judge]
    return {
        "n": len(expert),
        "exact_agreement": round(sum(e == j for e, j in zip(expert, judge)) / len(expert), 2),
        "pass_fail_agreement": round(sum(e == j for e, j in zip(expert_pass, judge_pass)) / len(expert), 2),
        "kappa_pass_fail": round(cohen_kappa_score(expert_pass, judge_pass), 2),
        "kappa_weighted": round(cohen_kappa_score(expert, judge, weights="quadratic"), 2),
        "spearman": round(pd.Series(expert).rank().corr(pd.Series(judge).rank()), 2),   # Pearson of the ranks
    }


# --- results table ---

def pct(values: list[float]) -> str:
    """Average of 0/1 values as a percentage, e.g. '84 %'."""
    return f"{round(100 * sum(values) / len(values))} %" if values else "-"


def results_table(rows: list[dict]) -> dict[str, str]:
    """The headline metrics of one system. Answer metrics use the answerable questions only."""
    answerable = [r["scores"] for r in rows if r["category"] != "no_answer"]
    no_answer = [r["scores"] for r in rows if r["category"] == "no_answer"]
    latencies = sorted(r["latency_s"] for r in rows)
    return {
        "Correct source found (at least one)": pct([s["retrieval_hit"] for s in answerable]),
        "All expected sources found": pct([s["retrieval_recall"] for s in answerable]),
        "Answer correct (judge >= 4)": pct([s["answer_correct"] for s in answerable]),
        "Citations correct": pct([s["citation_correct"] for s in answerable]),
        'Correct "I don\'t know" (no answer exists)': f"{int(sum(s['correct_abstention'] for s in no_answer))}/{len(no_answer)}",
        'Wrong "I don\'t know" (answer exists)': f"{int(sum(s['abstained'] for s in answerable))}/{len(answerable)}",
        "Median latency": f"{latencies[len(latencies) // 2]:.1f} s",
    }


def correct_by_category(rows: list[dict]) -> dict[str, str]:
    """Share of correct answers (judge >= 4) per question category."""
    return {c: pct([r["scores"]["answer_correct"] for r in rows if r["category"] == c]) for c in CATEGORIES}
