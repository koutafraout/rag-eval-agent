"""Step 5: ask a question, e.g.  uv run python scripts/demo.py "Which test of HPV-7 failed?" """

import argparse

from rag_eval_agent.baseline_rag import answer_question


def main() -> None:
    """Answer one question and print the answer, its citations and the chunks it used."""
    parser = argparse.ArgumentParser(description="Ask a question about the AX-200 documents.")
    parser.add_argument("question")
    args = parser.parse_args()

    result = answer_question(args.question)
    print(f"\nAnswer:    {result.answer}")
    print(f"Citations: {', '.join(result.citations) or '-'}")
    print(f"Retrieved: {', '.join(result.retrieved)}")


if __name__ == "__main__":
    main()
