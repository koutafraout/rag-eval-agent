"""Step 4a: document-type classifier (TF-IDF + logistic regression), evaluated with cross-validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from rag_eval_agent.config import CV_FOLDS, SEED
from rag_eval_agent.ingest import read_document, split_sections


def body_text(markdown: str) -> str:
    """Return only the section bodies: the title and header lines name the type ('Test Report TR-001'), which would leak the label."""
    _, sections = split_sections(markdown)
    return "\n".join(body for name, body in sections if name != "header")


def load_dataset(docs_dir: Path, ground_truth_csv: Path) -> pd.DataFrame:
    """Return one row per document: doc_id, text (body only) and the true doc_type."""
    truth = pd.read_csv(ground_truth_csv)
    truth["text"] = [body_text(read_document(docs_dir / f)) for f in truth["file"]]
    return truth[["doc_id", "text", "doc_type"]]


def make_classifier(balanced: bool = True) -> Pipeline:
    """TF-IDF turns text into word weights; logistic regression learns one weight per word and class.

    balanced=True weights each class by 1 / its size, so the 4 NCRs count as much as the 16 maintenance reports.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced" if balanced else None)),
    ])


def cross_validate(data: pd.DataFrame, balanced: bool = True) -> tuple[dict[str, float], pd.DataFrame]:
    """Predict every document with a model that did not see it; return metrics and the confusion matrix."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    predicted = cross_val_predict(make_classifier(balanced), data["text"], data["doc_type"], cv=folds)
    labels = sorted(data["doc_type"].unique())
    metrics = {"accuracy": round(accuracy_score(data["doc_type"], predicted), 3),
               "macro_f1": round(f1_score(data["doc_type"], predicted, average="macro"), 3)}
    matrix = pd.DataFrame(confusion_matrix(data["doc_type"], predicted, labels=labels),
                          index=labels, columns=labels)
    return metrics, matrix


def top_words(model: Pipeline, n: int = 5) -> dict[str, list[str]]:
    """Return the n words that push most strongly towards each class (what the model learned)."""
    words = model.named_steps["tfidf"].get_feature_names_out()
    logreg = model.named_steps["logreg"]
    weights = logreg.coef_
    if len(logreg.classes_) == 2:          # binary: scikit-learn stores one row, for the second class only
        weights = [-weights[0], weights[0]]
    return {label: [words[i] for i in w.argsort()[::-1][:n]] for label, w in zip(logreg.classes_, weights)}
