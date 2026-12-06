"""Step 6.4: rate 25 answers yourself (blind), then compare your grades with the LLM judge.

    uv run python scripts/rate_answers.py   # asks one answer at a time; you can stop with Ctrl+C and continue later

You see the question, the expert answer and a system's answer, but not which system wrote it and not the
judge's score, so neither can influence you.
"""

import pandas as pd

from rag_eval_agent.config import EVAL_RUNS_DIR, EVAL_SET_JSONL, EXPERT_RATINGS_CSV, SEED
from rag_eval_agent.evaluation import SYSTEMS, agreement, load_eval_set, load_rows, pick_answers_to_rate

RUBRIC = "5 all facts | 4 minor detail missing | 3 important fact missing | 2 mostly wrong | 1 wrong"


def load_sheet(rows_by_system: dict) -> pd.DataFrame:
    """Open the rating sheet, or create it the first time."""
    if EXPERT_RATINGS_CSV.exists():
        return pd.read_csv(EXPERT_RATINGS_CSV, dtype={"expert_score": "string"}).fillna({"expert_score": ""})
    sheet = pd.DataFrame(pick_answers_to_rate(rows_by_system, SEED))
    sheet.to_csv(EXPERT_RATINGS_CSV, index=False)
    return sheet


def ask_score() -> str:
    """Ask until the answer is a digit from 1 to 5."""
    while (score := input("Your score (1-5): ").strip()) not in {"1", "2", "3", "4", "5"}:
        print("Please type 1, 2, 3, 4 or 5.")
    return score


def main() -> None:
    """Rate every unrated answer, then print the agreement between you and the judge."""
    rows_by_system = {s: {r["id"]: r for r in load_rows(EVAL_RUNS_DIR / f"{s}.jsonl")} for s in SYSTEMS}
    expert_answer = {item.id: item.expert_answer for item in load_eval_set(EVAL_SET_JSONL)}
    sheet = load_sheet({s: list(rows.values()) for s, rows in rows_by_system.items()})

    todo = sheet.index[sheet["expert_score"] == ""]
    for n, i in enumerate(todo, start=1):
        row = rows_by_system[sheet.at[i, "system"]][sheet.at[i, "id"]]
        print(f"\n--- {n}/{len(todo)} ---------------------------------------------")
        print(f"QUESTION:      {row['question']}")
        print(f"EXPERT ANSWER: {expert_answer[row['id']]}")
        print(f"ANSWER:        {row['answer']}")
        print(RUBRIC)
        sheet.at[i, "expert_score"] = ask_score()
        sheet.to_csv(EXPERT_RATINGS_CSV, index=False)   # save after every answer

    rated = [rows_by_system[sys][i] for sys, i in zip(sheet["system"], sheet["id"])]
    expert = [int(score) for score in sheet["expert_score"]]
    judge = [int(row["judge_score"]) for row in rated]
    by_llm = [not row["judge_reason"].startswith("Rule:") for row in rated]   # "I don't know" cases are graded by rule
    print_agreement("all rated answers", expert, judge)
    print_agreement("only answers graded by the LLM (without the rule cases)",
                    [e for e, keep in zip(expert, by_llm) if keep], [j for j, keep in zip(judge, by_llm) if keep])


def print_agreement(title: str, expert: list[int], judge: list[int]) -> None:
    """Print the agreement metrics between you and the judge."""
    print(f"\nAgreement with the judge, {title}:")
    for name, value in agreement(expert, judge).items():
        print(f"  {name:20} {value}")


if __name__ == "__main__":
    main()
