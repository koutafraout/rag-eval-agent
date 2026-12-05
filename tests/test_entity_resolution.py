"""Tests for entity resolution of part names (Step 4b)."""

from rag_eval_agent.entity_resolution import (acronym, build_registry, canonical_name, cluster_names, is_match,
                                              naive_match, normalise, pair_metrics, resolve_part, similarity)

HPV7 = ["HPV-7", "HPV 07", "Hydraulic Pump Valve 7", "hyd. pump valve #7"]


def test_normalise():
    assert normalise("hyd. pump valve #7") == "hydraulic pump valve 7"
    assert normalise("HPV 07") == "hpv 7"
    assert normalise("oil cooler pmp #4") == "oil cooler pump 4"


def test_acronym():
    assert acronym("hydraulic pump valve") == "hpv"
    assert acronym("hpv") == "hpv"


def test_all_spellings_of_one_part_match():
    assert all(is_match(a, b) for a in HPV7 for b in HPV7)


def test_different_number_never_matches():
    assert similarity("HPV-7", "HPV-17") == 0.0
    assert not is_match("Hydraulic Pump Valve 7", "hyd. pump valve #17")


def test_naive_match_falls_into_the_trap():
    assert naive_match("HPV-7", "HPV-17")            # 91 % similar as raw strings
    assert not naive_match("HPV-7", "HPV 07")         # but misses a real alias


def test_fuzzy_fallback_when_the_acronym_differs():
    # "Pumpvalve" written as one word gives the acronym "hp", not "hpv"; the fuzzy fallback still matches it
    assert similarity("Hydraulic Pumpvalve 7", "Hydraulic Pump Valve 7") < 100
    assert is_match("Hydraulic Pumpvalve 7", "Hydraulic Pump Valve 7")


def test_cluster_names_and_canonical_name():
    groups = cluster_names(HPV7 + ["HPV-17", "HPV 17"])
    assert sorted(map(sorted, groups)) == sorted([sorted(HPV7), sorted(["HPV-17", "HPV 17"])])
    assert canonical_name(["Hydraulic Pump Valve 7", "HPV 07"]) == "HPV-7"


def test_build_registry_merges_documents_of_all_aliases():
    registry = build_registry({"HPV-7": {"TR-001"}, "hyd. pump valve #7": {"NCR-001"}, "HPV-17": {"TR-003"}})
    assert registry == {"HPV-17": {"aliases": ["HPV-17"], "doc_ids": ["TR-003"]},
                        "HPV-7": {"aliases": ["HPV-7", "hyd. pump valve #7"], "doc_ids": ["NCR-001", "TR-001"]}}


def test_pair_metrics():
    truth = {"a": "P1", "b": "P1", "c": "P2"}
    assert pair_metrics([["a", "b"], ["c"]], truth) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert pair_metrics([["a", "b", "c"]], truth) == {"precision": 0.333, "recall": 1.0, "f1": 0.5}


REGISTRY = {"HPV-7": {"aliases": ["HPV-7", "Hydraulic Pump Valve 7"], "doc_ids": ["TR-001"]},
            "HPV-17": {"aliases": ["HPV-17", "Hydraulic Pump Valve 17"], "doc_ids": ["TR-003"]},
            "CTV-5": {"aliases": ["CTV-5", "Cabin Temperature Valve 5"], "doc_ids": ["TR-008"]}}


def test_resolve_part_with_number_finds_one_part():
    assert resolve_part("hyd. pump valve #7", REGISTRY) == ["HPV-7"]
    assert resolve_part("HPV 17", REGISTRY) == ["HPV-17"]


def test_resolve_part_without_number_lists_all_candidates():
    assert sorted(resolve_part("hydraulic pump valve", REGISTRY)) == ["HPV-17", "HPV-7"]
    assert sorted(resolve_part("valve", REGISTRY)) == ["CTV-5", "HPV-17", "HPV-7"]


def test_resolve_part_unknown_name_or_number():
    assert resolve_part("wing spar", REGISTRY) == []
    assert resolve_part("Hydraulic Pump Valve 9", REGISTRY) == []
