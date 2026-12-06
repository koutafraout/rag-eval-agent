"""Step 6: upload the eval set to LangFuse, run baseline and agent as experiments, print a summary.

    uv run python scripts/run_eval.py              # all 25 questions, both systems (about 5 minutes)
    uv run python scripts/run_eval.py --limit 3    # quick check with 3 questions
"""

import argparse

import pandas as pd

from rag_eval_agent.config import EVAL_SET_JSONL
from rag_eval_agent.evaluation import SYSTEMS, load_eval_set, run_experiment, upload_dataset


def summary(rows_by_system: dict[str, list[dict]]) -> pd.DataFrame:
    """Average each score per system (scores missing for a question type are skipped)."""
    table = {system: pd.DataFrame([r["scores"] for r in rows]).mean().round(2)
             for system, rows in rows_by_system.items()}
    return pd.DataFrame(table)


def main() -> None:
    """Upload, run both systems, print the averages."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions (quick check)")
    args = parser.parse_args()

    items = load_eval_set(EVAL_SET_JSONL)
    upload_dataset(items)
    print(f"Uploaded {len(items)} questions to LangFuse\n")

    rows_by_system = {}
    for system in SYSTEMS:
        print(f"Running {system} ...")
        rows_by_system[system] = run_experiment(system, args.limit)

    print("\nAverage scores (rule-based):")
    print(summary(rows_by_system).to_string())


if __name__ == "__main__":
    main()
