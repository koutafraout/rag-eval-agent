"""Step 6: evaluation. Load the eval set; metrics, LLM judge and judge-vs-expert agreement follow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("fact", "multi_doc", "alias", "no_answer")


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
