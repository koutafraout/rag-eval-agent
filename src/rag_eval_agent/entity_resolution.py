"""Step 4b: entity resolution. Decide which part-name spellings mean the same part, and build a parts registry.

Pipeline: normalise each name -> compare pairs (same number + similar words) -> group matches into clusters.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from itertools import combinations

from rapidfuzz import fuzz

from rag_eval_agent.config import MATCH_THRESHOLD, PARTS_REGISTRY_JSON

ABBREVIATIONS = {"hyd": "hydraulic", "ctrl": "control", "press": "pressure", "temp": "temperature",
                 "ldg": "landing", "pmp": "pump"}


def normalise(name: str) -> str:
    """Lower case, drop '#', '-' and '.', expand abbreviations, drop leading zeros: 'hyd. pump valve #07' -> 'hydraulic pump valve 7'."""
    tokens = re.sub(r"[#\-.]", " ", name.lower()).split()
    tokens = [ABBREVIATIONS.get(t, t) for t in tokens]
    tokens = [t.lstrip("0") or "0" if t.isdigit() else t for t in tokens]
    return " ".join(tokens)


def split_number(name: str) -> tuple[str, str]:
    """Split a normalised name into (words, part number): 'hydraulic pump valve 7' -> ('hydraulic pump valve', '7')."""
    *words, number = name.split()
    return " ".join(words), number


def acronym(words: str) -> str:
    """Return the short code of the words: 'hydraulic pump valve' -> 'hpv'; a code like 'hpv' stays 'hpv'."""
    parts = words.split()
    return parts[0] if len(parts) == 1 else "".join(w[0] for w in parts)


def similarity(a: str, b: str) -> float:
    """Score two raw names from 0 to 100. Different part numbers always give 0, so HPV-7 never matches HPV-17."""
    words_a, number_a = split_number(normalise(a))
    words_b, number_b = split_number(normalise(b))
    if number_a != number_b:
        return 0.0
    if acronym(words_a) == acronym(words_b):
        return 100.0
    return fuzz.token_sort_ratio(words_a, words_b)   # fallback for spellings the rules don't cover


def is_match(a: str, b: str, threshold: float = MATCH_THRESHOLD) -> bool:
    """True if two names are judged to be the same part."""
    return similarity(a, b) >= threshold


def naive_match(a: str, b: str, threshold: float = MATCH_THRESHOLD) -> bool:
    """Baseline for comparison: plain fuzzy matching on the raw lower-case strings."""
    return fuzz.ratio(a.lower(), b.lower()) >= threshold


def cluster_names(names: list[str], match=is_match) -> list[list[str]]:
    """Group names so that matching names end up in the same group (connected components of the match graph)."""
    group_of = {name: i for i, name in enumerate(names)}            # every name starts in its own group
    for a, b in combinations(names, 2):
        if match(a, b) and group_of[a] != group_of[b]:
            old, new = group_of[b], group_of[a]
            group_of = {n: new if g == old else g for n, g in group_of.items()}   # merge b's group into a's
    groups: dict[int, list[str]] = {}
    for name in names:
        groups.setdefault(group_of[name], []).append(name)
    return sorted(groups.values())


def canonical_name(names: list[str]) -> str:
    """Pick one ID for a group, in code form: ['Hydraulic Pump Valve 7', 'HPV 07'] -> 'HPV-7'."""
    words, number = split_number(normalise(names[0]))
    return f"{acronym(words).upper()}-{number}"


def build_registry(docs_by_name: dict[str, set[str]]) -> dict[str, dict[str, list[str]]]:
    """Build the parts registry: canonical ID -> its aliases and the documents that mention any of them."""
    registry = {}
    for group in cluster_names(sorted(docs_by_name)):
        doc_ids = set().union(*(docs_by_name[name] for name in group))
        registry[canonical_name(group)] = {"aliases": sorted(group), "doc_ids": sorted(doc_ids)}
    return dict(sorted(registry.items()))


def pair_metrics(groups: list[list[str]], true_part: dict[str, str]) -> dict[str, float]:
    """Precision, recall and F1 over all name pairs: a pair is positive if both names are in the same group."""
    predicted = {frozenset(p) for g in groups for p in combinations(g, 2)}
    actual = {frozenset((a, b)) for a, b in combinations(sorted(true_part), 2) if true_part[a] == true_part[b]}
    tp = len(predicted & actual)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(actual) if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


@lru_cache(maxsize=1)
def load_registry() -> dict[str, dict[str, list[str]]]:
    """Read the parts registry written by scripts/train_models.py (read once, then cached)."""
    return json.loads(PARTS_REGISTRY_JSON.read_text())


def resolve_part(name: str, registry: dict, threshold: float = MATCH_THRESHOLD) -> list[str]:
    """Return the IDs of all parts a name may refer to, best first.

    With a number ('hyd. pump valve #7') the number must match, so the answer is usually one part.
    Without a number ('hydraulic pump valve') several parts can match; the caller has to choose.
    """
    tokens = normalise(name).split()
    number = tokens.pop() if tokens and tokens[-1].isdigit() else None
    words = " ".join(tokens)
    scores = {}
    for part_id, entry in registry.items():
        best = 0.0
        for alias in entry["aliases"]:
            alias_words, alias_number = split_number(normalise(alias))
            if number and number != alias_number:
                continue
            score = 100.0 if acronym(words) == acronym(alias_words) else fuzz.token_set_ratio(words, alias_words)
            best = max(best, score)
        scores[part_id] = best
    return [p for p, s in sorted(scores.items(), key=lambda item: -item[1]) if s >= threshold]
