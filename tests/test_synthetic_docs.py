"""Tests for the synthetic document generator (Step 2)."""

from rag_eval_agent.synthetic_docs import DOC_TYPES, PARTS, build_documents, make_doc_id


def test_make_doc_id_pads_number():
    assert make_doc_id("test_report", 3) == "TR-003"
    assert make_doc_id("ncr", 12) == "NCR-012"


def test_same_seed_gives_same_documents():
    assert build_documents(42) == build_documents(42)


def test_all_types_present_and_ids_unique():
    docs = build_documents(42)
    assert {d.doc_type for d in docs} == set(DOC_TYPES)
    assert len({d.doc_id for d in docs}) == len(docs)
    assert 35 <= len(docs) <= 45


def test_every_alias_is_used_and_appears_in_text():
    docs = build_documents(42)
    for part in PARTS:
        used = {m for d in docs if d.part_id == part.part_id for m in d.mentions}
        assert used == set(part.aliases), part.part_id
    for d in docs:
        for m in d.mentions:
            assert m in d.text, (d.doc_id, m)


def test_each_ncr_links_a_failed_test_and_a_passed_retest():
    docs = {d.doc_id: d for d in build_documents(42)}
    ncrs = [d for d in docs.values() if d.doc_type == "ncr"]
    assert len(ncrs) == sum(p.failure is not None for p in PARTS)
    for ncr in ncrs:
        failed = [d for d in docs.values() if d.doc_type == "test_report" and ncr.doc_id in d.text and "FAIL" in d.text]
        retest = [d for d in docs.values() if d.doc_type == "test_report" and ncr.doc_id in d.text and "PASS" in d.text]
        assert len(failed) == 1 and len(retest) == 1, ncr.doc_id
        assert failed[0].part_id == retest[0].part_id == ncr.part_id


def test_text_fits_pdf_font():
    # The built-in PDF font only supports Latin-1 characters.
    for d in build_documents(42):
        d.text.encode("latin-1")
