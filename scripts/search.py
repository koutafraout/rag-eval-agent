"""Step 3: try a search by hand, e.g.  uv run python scripts/search.py "pump valve test" --type test_report"""

import argparse

from rag_eval_agent.config import TOP_K
from rag_eval_agent.retrieval import search


def main() -> None:
    """Run one search and print the best chunks."""
    parser = argparse.ArgumentParser(description="Search the document chunks by meaning.")
    parser.add_argument("query")
    parser.add_argument("--type", dest="doc_type", help="specification, test_report, ncr or maintenance_report")
    parser.add_argument("-k", type=int, default=TOP_K, help="number of results")
    args = parser.parse_args()

    for r in search(args.query, args.k, args.doc_type):
        first_line = r.text.splitlines()[0]
        print(f"{r.score:.3f}  {r.chunk_id:<40} {first_line}")


if __name__ == "__main__":
    main()
