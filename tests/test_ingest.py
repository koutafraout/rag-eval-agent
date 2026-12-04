"""Tests for reading and chunking documents (Step 3)."""

import pandas as pd

from rag_eval_agent.config import PART_MENTIONS_CSV, RAW_DOCS_DIR
from rag_eval_agent.ingest import (chunk_document, chunk_folder, chunk_metadata, find_part_mentions,
                                   pdf_text_to_markdown, slug, split_sections)

MD = """# Test Report TR-001: proof pressure test of HPV-7

Document ID: TR-001
Date: 2025-02-10

## Result
FAIL
Leakage at the main seal at 4200 psi.
"""


def test_split_sections_finds_title_header_and_sections():
    title, sections = split_sections(MD)
    assert title == "Test Report TR-001: proof pressure test of HPV-7"
    assert sections == [("header", "Document ID: TR-001\nDate: 2025-02-10"),
                        ("Result", "FAIL\nLeakage at the main seal at 4200 psi.")]


def test_pdf_text_gets_the_same_sections_as_markdown():
    raw = ("Test Report TR-001: proof pressure test of HPV-7\n \nDocument ID: TR-001\nDate: 2025-02-10\n \n"
           "Result\nFAIL\nLeakage at the main seal at 4200 psi.")
    assert split_sections(pdf_text_to_markdown(raw)) == split_sections(MD)


def test_slug():
    assert slug("Root cause") == "root-cause"


def test_pdf_and_md_documents_give_the_same_kind_of_chunks():
    pdf = chunk_document(RAW_DOCS_DIR / "NCR-001.pdf")
    assert [c.section for c in pdf] == ["header", "Description of non-conformance", "Root cause",
                                       "Corrective action", "Status"]
    assert pdf[2].chunk_id == "NCR-001#root-cause"
    assert pdf[2].doc_type == "ncr"
    assert "fluorocarbon" not in pdf[2].text and "nitrile" in pdf[2].text


def test_every_document_is_chunked_with_unique_ids():
    chunks = chunk_folder(RAW_DOCS_DIR)
    assert len({c.doc_id for c in chunks}) == 40
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_find_part_mentions_all_three_spellings():
    text = "Leak on HPV-7 (also HPV 07). The Hydraulic Pump Valve 7 and the hyd. pump valve #7 were checked."
    assert find_part_mentions(text) == ("HPV-7", "HPV 07", "Hydraulic Pump Valve 7", "hyd. pump valve #7")


def test_find_part_mentions_ignores_other_ids():
    text = "Aircraft: AX-200, serial MSN 0012. Raised from NCR-001, test report TR-003, serial number SN-12345."
    assert find_part_mentions(text) == ()


def test_found_mentions_match_the_ground_truth():
    truth = pd.read_csv(PART_MENTIONS_CSV).groupby("doc_id")["mention"].apply(set).to_dict()
    found: dict[str, set[str]] = {}
    for c in chunk_folder(RAW_DOCS_DIR):
        found.setdefault(c.doc_id, set()).update(c.mentions)
    assert found == truth


def test_chunk_metadata_is_flat_strings():
    chunk = chunk_document(RAW_DOCS_DIR / "NCR-001.pdf")[1]
    meta = chunk_metadata(chunk)
    assert meta["doc_id"] == "NCR-001" and meta["section"] == "Description of non-conformance"
    assert meta["mentions"] == "Hydraulic Pump Valve 7; hyd. pump valve #7"
    assert all(isinstance(v, str) for v in meta.values())
