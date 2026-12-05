"""Step 5: ask a question, e.g.  uv run python scripts/demo.py "Which test of HPV-7 failed?" [--baseline]"""

import argparse

from rag_eval_agent.agent import run_agent
from rag_eval_agent.baseline_rag import answer_question
from rag_eval_agent.llm import flush_traces


def main() -> None:
    """Answer one question with the agent (default) or the baseline RAG, and show how."""
    parser = argparse.ArgumentParser(description="Ask a question about the AX-200 documents.")
    parser.add_argument("question")
    parser.add_argument("--baseline", action="store_true", help="use the simple RAG instead of the agent")
    args = parser.parse_args()

    if args.baseline:
        result = answer_question(args.question)
    else:
        result = run_agent(args.question)
        print(f"\nModel calls: {result.steps}")
        for call in result.tool_calls:
            print(f"  -> {call}")
    print(f"\nAnswer:    {result.answer}")
    print(f"Citations: {', '.join(result.citations) or '-'}")
    print(f"Retrieved: {', '.join(result.retrieved)}")
    flush_traces()   # send the trace to LangFuse before the program ends


if __name__ == "__main__":
    main()
