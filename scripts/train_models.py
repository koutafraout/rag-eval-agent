"""Step 4: entity resolution of part names (4b) and the document-type classifier (4a). Writes docs/results.md."""

import json

import pandas as pd

from rag_eval_agent.classifier import cross_validate, load_dataset, make_classifier, top_words
from rag_eval_agent.config import (CV_FOLDS, GROUND_TRUTH_CSV, PART_MENTIONS_CSV, PARTS_REGISTRY_JSON, PROJECT_ROOT,
                                  RAW_DOCS_DIR, RESULTS_MD)
from rag_eval_agent.entity_resolution import build_registry, cluster_names, naive_match, pair_metrics
from rag_eval_agent.ingest import chunk_folder


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (no extra library needed)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def docs_by_mention() -> dict[str, set[str]]:
    """Map each part-name spelling found by the regex (Step 3) to the documents that contain it."""
    found: dict[str, set[str]] = {}
    for chunk in chunk_folder(RAW_DOCS_DIR):
        for name in chunk.mentions:
            found.setdefault(name, set()).add(chunk.doc_id)
    return found


def coverage_table(registry: dict, docs_by_name: dict[str, set[str]]) -> pd.DataFrame:
    """Per part: how many of its documents one spelling finds, on average, versus the whole registry entry."""
    rows = []
    for part, entry in registry.items():
        one_name = sum(len(docs_by_name[a]) for a in entry["aliases"]) / len(entry["aliases"])
        rows.append({"part": part, "docs with one spelling (avg)": round(one_name, 1),
                     "docs via registry": len(entry["doc_ids"])})
    return pd.DataFrame(rows)


def entity_resolution_report() -> str:
    """Run entity resolution, save the registry and return the results as Markdown."""
    docs_by_name = docs_by_mention()
    names = sorted(docs_by_name)
    true_part = pd.read_csv(PART_MENTIONS_CSV).drop_duplicates("mention").set_index("mention")["part_id"].to_dict()

    metrics = pd.DataFrame([
        {"method": "naive fuzzy match (raw strings)", **pair_metrics(cluster_names(names, naive_match), true_part)},
        {"method": "normalise + same number + acronym/fuzzy", **pair_metrics(cluster_names(names), true_part)},
    ])

    registry = build_registry(docs_by_name)
    PARTS_REGISTRY_JSON.parent.mkdir(parents=True, exist_ok=True)
    PARTS_REGISTRY_JSON.write_text(json.dumps(registry, indent=2))

    coverage = coverage_table(registry, docs_by_name)
    print(f"Entity resolution: {len(names)} spellings -> {len(registry)} parts\n")
    print(metrics.to_string(index=False), "\n")
    print(coverage.to_string(index=False), "\n")
    print(f"Saved the parts registry to {PARTS_REGISTRY_JSON.relative_to(PROJECT_ROOT)}")

    return "\n".join([
        "## Step 4b: Entity resolution of part names", "",
        f"{len(names)} different spellings found by the regex in Step 3, grouped into {len(registry)} parts.",
        "Pair precision/recall: a pair of spellings counts as positive if both are in the same group.", "",
        markdown_table(metrics), "",
        "Documents found per part, with one spelling versus with the registry:", "",
        markdown_table(coverage), "",
    ])


def classifier_report() -> str:
    """Cross-validate the document-type classifier and return the results as Markdown."""
    data = load_dataset(RAW_DOCS_DIR, GROUND_TRUTH_CSV)
    plain_metrics, plain_matrix = cross_validate(data, balanced=False)
    metrics, matrix = cross_validate(data, balanced=True)
    table = pd.DataFrame([{"model": "TF-IDF + logistic regression", **plain_metrics},
                          {"model": "same, class_weight='balanced'", **metrics}])
    words = top_words(make_classifier().fit(data["text"], data["doc_type"]))
    words_table = pd.DataFrame([{"doc_type": k, "top words": ", ".join(v)} for k, v in words.items()])

    print(f"Document-type classifier: {len(data)} documents, {CV_FOLDS}-fold cross-validation\n")
    print(table.to_string(index=False), "\n")
    print("Confusion matrix without class weights (rows = true, columns = predicted):")
    print(plain_matrix, "\n")
    print("Confusion matrix with balanced class weights:")
    print(matrix, "\n")

    return "\n".join([
        "## Step 4a: Document-type classifier", "",
        f"{len(data)} documents, {CV_FOLDS}-fold stratified cross-validation: every document is predicted by a model "
        "that did not see it. Input: section text only; the title and header are removed because they name the type.", "",
        markdown_table(table), "",
        "Confusion matrix without class weights (rows = true type, columns = predicted). "
        "The 4 NCRs, the smallest class, are all wrong:", "",
        markdown_table(plain_matrix.reset_index(names="true \\ predicted")), "",
        "With balanced class weights:", "",
        markdown_table(matrix.reset_index(names="true \\ predicted")), "",
        "Words with the strongest weight per class:", "",
        markdown_table(words_table), "",
    ])


def main() -> None:
    """Run Step 4 and write docs/results.md."""
    report = entity_resolution_report() + "\n" + classifier_report()
    RESULTS_MD.write_text("# Results\n\nGenerated by `scripts/train_models.py`.\n\n" + report)
    print(f"Wrote {RESULTS_MD.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
