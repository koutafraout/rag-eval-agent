"""Tests for the document-type classifier (Step 4a)."""

import pandas as pd

from rag_eval_agent.classifier import body_text, cross_validate, load_dataset, make_classifier, top_words
from rag_eval_agent.config import GROUND_TRUTH_CSV, RAW_DOCS_DIR

MD = """# Test Report TR-001: proof pressure test of HPV-7

Document ID: TR-001

## Result
FAIL
"""


def test_body_text_removes_title_and_header():
    assert body_text(MD) == "FAIL"


def test_dataset_has_one_row_per_document_and_no_type_names_in_titles():
    data = load_dataset(RAW_DOCS_DIR, GROUND_TRUTH_CSV)
    assert len(data) == 40
    assert not data["text"].str.contains("Document ID").any()


def test_top_words_shows_what_the_model_learned():
    toy = pd.DataFrame({"text": ["pump leak", "pump leak again", "valve ok", "valve fine"],
                        "label": ["bad", "bad", "good", "good"]})
    model = make_classifier().fit(toy["text"], toy["label"])
    words = top_words(model, n=3)
    assert set(words["bad"]) <= {"pump", "leak", "pump leak", "again", "leak again"}
    assert set(words["good"]) <= {"valve", "ok", "valve ok", "fine", "valve fine"}


def test_balanced_weights_fix_the_small_ncr_class():
    data = load_dataset(RAW_DOCS_DIR, GROUND_TRUTH_CSV)
    _, plain = cross_validate(data, balanced=False)
    metrics, balanced = cross_validate(data, balanced=True)
    assert balanced.loc["ncr", "ncr"] > plain.loc["ncr", "ncr"]
    assert metrics["macro_f1"] >= 0.9
