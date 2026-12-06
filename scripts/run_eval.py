"""Step 6: upload the eval set to LangFuse, run baseline and agent as experiments, judge the answers, summarise.

    uv run python scripts/run_eval.py               # all 25 questions, both systems, then the judge (~8 minutes)
    uv run python scripts/run_eval.py --limit 3     # quick check with 3 questions
    uv run python scripts/run_eval.py --judge-only  # only (re)judge the answers saved in data/eval/runs/
"""

import argparse

import pandas as pd

from rag_eval_agent.config import EVAL_SET_JSONL
from rag_eval_agent.evaluation import SYSTEMS, judge_run, load_eval_set, run_experiment, upload_dataset


def summary(rows_by_system: dict[str, list[dict]]) -> pd.DataFrame:
    """Average each score per system (scores missing for a question type are skipped)."""
    table = {system: pd.DataFrame([r["scores"] for r in rows]).mean().round(2)
             for system, rows in rows_by_system.items()}
    return pd.DataFrame(table)


def main() -> None:
    """Upload, run both systems, print the averages."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions (quick check)")
    parser.add_argument("--judge-only", action="store_true", help="skip the runs, judge the saved answers")
    args = parser.parse_args()

    items = load_eval_set(EVAL_SET_JSONL)
    if not args.judge_only:
        upload_dataset(items)
        print(f"Uploaded {len(items)} questions to LangFuse\n")
        for system in SYSTEMS:
            print(f"Running {system} ...")
            run_experiment(system, args.limit)

    rows_by_system = {}
    for system in SYSTEMS:
        print(f"Judging {system} ...")
        rows_by_system[system] = judge_run(system, items)

    print("\nAverage scores:")
    print(summary(rows_by_system).to_string())


if __name__ == "__main__":
    main()
