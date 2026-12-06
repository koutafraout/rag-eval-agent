"""Tests for the evaluation (Step 6)."""

import re

import pandas as pd

from rag_eval_agent.config import EVAL_SET_JSONL, GROUND_TRUTH_CSV, RAW_DOCS_DIR
from rag_eval_agent.evaluation import (CATEGORIES, abstention_score, agreement, correct_by_category, docs_of, pct,
                                      pick_answers_to_rate, results_table, is_abstention, load_eval_set, load_rows,
                                      parse_judgement, rule_scores, save_rows)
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


def test_docs_of():
    assert docs_of(["NCR-001#root-cause", "NCR-001#status", "TR-001#result"]) == ["NCR-001", "TR-001"]


def test_is_abstention():
    assert is_abstention("I don't know.") and is_abstention("i don't know, sorry")
    assert is_abstention("The pressure of HPV-27 is not specified in the sources. I don't know.")
    assert not is_abstention("The pressure is 3000 psi [SPEC-002].")


def output(answer, citations, retrieved):
    return {"answer": answer, "citations": citations, "retrieved_docs": retrieved, "latency_s": 1.5}


def test_rule_scores_for_a_good_answer():
    scores = rule_scores(output("Leak [TR-001]. Seal changed [NCR-001].", ["TR-001", "NCR-001"],
                                ["TR-001", "NCR-001", "MR-001"]), ["TR-001", "NCR-001"], "multi_doc")
    assert scores == {"latency_s": 1.5, "abstained": 0.0, "retrieval_hit": 1.0, "retrieval_recall": 1.0,
                      "citation_correct": 1.0}


def test_rule_scores_partial_retrieval_and_wrong_citation():
    scores = rule_scores(output("Leak [MR-001].", ["MR-001"], ["TR-001", "MR-001"]), ["TR-001", "NCR-001"], "multi_doc")
    assert scores["retrieval_hit"] == 1.0 and scores["retrieval_recall"] == 0.5 and scores["citation_correct"] == 0.0


def test_rule_scores_for_no_answer_questions():
    assert rule_scores(output("I don't know.", [], []), [], "no_answer")["correct_abstention"] == 1.0
    scores = rule_scores(output("It is 3000 psi [SPEC-002].", ["SPEC-002"], ["SPEC-002"]), [], "no_answer")
    assert scores["correct_abstention"] == 0.0 and "retrieval_hit" not in scores


def test_save_and_load_rows(tmp_path):
    rows = [{"id": "fact-01", "scores": {"abstained": 0.0}}]
    save_rows(rows, tmp_path / "runs" / "x.jsonl")
    assert load_rows(tmp_path / "runs" / "x.jsonl") == rows


def test_parse_judgement():
    assert parse_judgement('{"score": 4, "reason": "Minor detail missing."}') == (4, "Minor detail missing.")
    assert parse_judgement('Sure! {"score": 5, "reason": "ok"} Done.') == (5, "ok")
    assert parse_judgement("Score: 3 - partly right")[0] == 3      # broken JSON: first digit 1-5


def test_parse_judgement_without_score_raises():
    import pytest
    with pytest.raises(ValueError):
        parse_judgement("no idea")


def test_abstention_score():
    assert abstention_score("I don't know.", "I don't know.")[0] == 5
    assert abstention_score("I don't know.", "It costs 500 euros.")[0] == 1
    assert abstention_score("18 kN.", "I don't know.")[0] == 1
    assert abstention_score("18 kN.", "It is 18 kN [SPEC-003].") is None     # a real answer: the LLM judges


def test_pick_answers_to_rate_one_per_question_from_both_systems():
    rows = {s: [{"id": f"q{i:02d}"} for i in range(25)] for s in ("baseline", "agent")}
    picked = pick_answers_to_rate(rows, seed=42)
    assert sorted(p["id"] for p in picked) == [f"q{i:02d}" for i in range(25)]
    assert {p["system"] for p in picked} == {"baseline", "agent"}
    assert picked == pick_answers_to_rate(rows, seed=42)          # same seed, same sheet
    assert [p["id"] for p in picked] != sorted(p["id"] for p in picked)   # shuffled


def test_agreement_perfect_and_partial():
    perfect = agreement([5, 4, 1, 2, 5], [5, 4, 1, 2, 5])
    assert perfect["exact_agreement"] == 1.0 and perfect["kappa_weighted"] == 1.0 and perfect["spearman"] == 1.0
    close = agreement([5, 4, 1, 2, 5], [4, 4, 1, 1, 5])
    assert close["exact_agreement"] == 0.6 and close["pass_fail_agreement"] == 1.0
    assert 0.8 < close["kappa_weighted"] < 1.0                  # small disagreements cost little


def test_pct():
    assert pct([1.0, 1.0, 0.0, 1.0]) == "75 %" and pct([]) == "-"


def run_row(category, correct, abstained, latency=1.0):
    scores = {"answer_correct": correct, "abstained": abstained, "retrieval_hit": correct,
              "retrieval_recall": correct, "citation_correct": correct}
    if category == "no_answer":
        scores = {"abstained": abstained, "correct_abstention": abstained, "answer_correct": abstained}
    return {"category": category, "scores": scores, "latency_s": latency}


def test_results_table_counts_answerable_and_no_answer_separately():
    rows = [run_row("fact", 1.0, 0.0, 2.0), run_row("fact", 0.0, 1.0, 4.0), run_row("no_answer", 1.0, 1.0, 1.0)]
    table = results_table(rows)
    assert table["Answer correct (judge >= 4)"] == "50 %"
    assert table['Correct "I don\'t know" (no answer exists)'] == "1/1"
    assert table['Wrong "I don\'t know" (answer exists)'] == "1/2"
    assert table["Median latency"] == "2.0 s"
    assert correct_by_category(rows)["fact"] == "50 %" and correct_by_category(rows)["alias"] == "-"
