"""Step 2: write the synthetic documents (.md and .pdf) and the ground-truth files to data/raw/."""

import shutil
from pathlib import Path

import pandas as pd
from fpdf import FPDF

from rag_eval_agent.config import GROUND_TRUTH_CSV, PART_MENTIONS_CSV, RAW_DOCS_DIR, SEED
from rag_eval_agent.synthetic_docs import Document, build_documents


def write_pdf(text: str, path: Path) -> None:
    """Render Markdown-like text as a simple PDF (headings in bold)."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    for line in text.splitlines():
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.multi_cell(0, 8, line[2:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, line[3:], new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5, line or " ", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def write_document(doc: Document, folder: Path) -> Path:
    """Write one document as .md or .pdf and return its path."""
    path = folder / f"{doc.doc_id}.{doc.fmt}"
    if doc.fmt == "pdf":
        write_pdf(doc.text, path)
    else:
        path.write_text(doc.text, encoding="utf-8")
    return path


def main() -> None:
    """Generate all documents and save the ground truth."""
    docs = build_documents(SEED)

    shutil.rmtree(RAW_DOCS_DIR, ignore_errors=True)   # start clean, so old files don't linger
    RAW_DOCS_DIR.mkdir(parents=True)

    truth_rows, mention_rows = [], []
    for doc in docs:
        path = write_document(doc, RAW_DOCS_DIR)
        truth_rows.append({"doc_id": doc.doc_id, "doc_type": doc.doc_type, "part_id": doc.part_id,
                           "format": doc.fmt, "file": path.name, "title": doc.title})
        mention_rows += [{"doc_id": doc.doc_id, "mention": m, "part_id": doc.part_id} for m in doc.mentions]

    truth = pd.DataFrame(truth_rows)
    truth.to_csv(GROUND_TRUTH_CSV, index=False)
    pd.DataFrame(mention_rows).to_csv(PART_MENTIONS_CSV, index=False)

    print(f"Wrote {len(docs)} documents to {RAW_DOCS_DIR.relative_to(RAW_DOCS_DIR.parents[2])}/\n")
    print(pd.crosstab(truth["doc_type"], truth["format"], margins=True, margins_name="total"), "\n")
    print(f"Part-name mentions: {len(mention_rows)} "
          f"({pd.DataFrame(mention_rows)['mention'].nunique()} different spellings of {truth['part_id'].nunique()} parts)")


if __name__ == "__main__":
    main()
