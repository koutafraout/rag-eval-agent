"""Tests for the evaluation (Step 6)."""

import re

import pandas as pd

from rag_eval_agent.config import EVAL_SET_JSONL, GROUND_TRUTH_CSV, RAW_DOCS_DIR
from rag_eval_agent.evaluation import CATEGORIES, load_eval_set
from rag_eval_agent.ingest import read_document


def test_eval_set_shape():
    items = load_eval_set(EVAL_SET_JSONL)
    assert len(items) == 25
    assert len({i.id for i in items}) == 25
    assert {i.category for i in items} == set(CATEGORIES)
    assert sum(i.category == "no_answer" for i in items) == 3


def test_expected_documents_exist_and_only_no_answer_has_none():
    known = set(pd.read_csv(GROUND_TRUTH_CSV)["doc_id"])
    for item in load_eval_set(EVAL_SET_JSONL):
        assert set(item.expected_doc_ids) <= known, item.id
        assert (item.category == "no_answer") == (not item.expected_doc_ids), item.id


def test_numbers_in_expert_answers_appear_in_the_expected_documents():
    # A cheap check of the expert answers: every number they mention must be written in one of the sources.
    files = pd.read_csv(GROUND_TRUTH_CSV).set_index("doc_id")["file"]
    for item in load_eval_set(EVAL_SET_JSONL):
        sources = " ".join(read_document(RAW_DOCS_DIR / files[d]) for d in item.expected_doc_ids)
        for number in re.findall(r"\b\d+(?:\.\d+)?\b", item.expert_answer):
            assert number in sources, (item.id, number)
