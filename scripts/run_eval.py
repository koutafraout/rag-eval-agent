"""Step 6: upload the eval set to LangFuse, run baseline and agent as experiments, judge the answers, summarise.

    uv run python scripts/run_eval.py               # all 25 questions, both systems, then the judge (~8 minutes)
    uv run python scripts/run_eval.py --limit 3     # quick check with 3 questions
    uv run python scripts/run_eval.py --judge-only  # only (re)judge the answers saved in data/eval/runs/
    uv run python scripts/run_eval.py --report-only # only rewrite the tables in docs/results.md from saved runs
"""

import argparse

import pandas as pd

from rag_eval_agent.config import EVAL_RUNS_DIR, EVAL_SET_JSONL, RESULTS_MD
from rag_eval_agent.evaluation import (SYSTEMS, correct_by_category, judge_run, load_eval_set, load_rows,
                                       results_table, run_experiment, upload_dataset)
from rag_eval_agent.report import markdown_table, write_section

NAMES = {"baseline": "Baseline RAG", "agent": "Agent + ER"}


def report(rows_by_system: dict[str, list[dict]], n_questions: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build the headline table, the per-category table and the Markdown section for docs/results.md."""
    main = pd.DataFrame({NAMES[s]: results_table(rows) for s, rows in rows_by_system.items()})
    main.loc["Judge vs. expert agreement"] = "not measured"
    by_cat = pd.DataFrame({NAMES[s]: correct_by_category(rows) for s, rows in rows_by_system.items()})
    section = "\n".join([
        "## Step 6: Evaluation: baseline RAG vs. agent", "",
        f"{n_questions} questions with expert answers and expected documents (`data/eval/eval_set.jsonl`): "
        "8 facts, 7 multi-document, 7 part-name variants, 3 with no answer in the documents. "
        "Same local model (Qwen3-8B, 4-bit, vLLM) for both systems and for the judge. Runs and scores are in LangFuse "
        "(dataset `ax200-eval`).", "",
        markdown_table(main.reset_index(names="Metric")), "",
        "Answer correct (judge >= 4) per question type:", "",
        markdown_table(by_cat.reset_index(names="Question type")), "",
    ])
    return main, by_cat, section


def main() -> None:
    """Upload, run both systems, print the averages."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions (quick check)")
    parser.add_argument("--judge-only", action="store_true", help="skip the runs, judge the saved answers")
    parser.add_argument("--report-only", action="store_true", help="only rewrite the tables from the saved runs")
    args = parser.parse_args()

    items = load_eval_set(EVAL_SET_JSONL)
    if args.report_only:
        rows_by_system = {s: load_rows(EVAL_RUNS_DIR / f"{s}.jsonl") for s in SYSTEMS}
    else:
        rows_by_system = run_and_judge(items, args.judge_only, args.limit)

    main_table, by_category, section = report(rows_by_system, len(items))
    print(main_table.to_string(), "\n")
    print(by_category.to_string())
    write_section(RESULTS_MD, "step6", section)
    print(f"\nWrote {RESULTS_MD.name}")


def run_and_judge(items: list, judge_only: bool, limit: int | None) -> dict[str, list[dict]]:
    """Upload and run both systems (unless judge_only), then judge their answers."""
    if not judge_only:
        upload_dataset(items)
        print(f"Uploaded {len(items)} questions to LangFuse\n")
        for system in SYSTEMS:
            print(f"Running {system} ...")
            run_experiment(system, limit)

    rows_by_system = {}
    for system in SYSTEMS:
        print(f"Judging {system} ...")
        rows_by_system[system] = judge_run(system, items)
    return rows_by_system


if __name__ == "__main__":
    main()
