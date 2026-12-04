"""Step 3: chunk all documents, embed the chunks and store them in Chroma (data/processed/chroma/)."""

from collections import Counter

from rag_eval_agent.config import CHROMA_DIR, EMBED_MODEL, PROJECT_ROOT, RAW_DOCS_DIR
from rag_eval_agent.ingest import build_index, chunk_folder


def main() -> None:
    """Build the search index from the raw documents and print a short summary."""
    chunks = chunk_folder(RAW_DOCS_DIR)
    print(f"Read {len({c.doc_id for c in chunks})} documents -> {len(chunks)} chunks")
    print("  by format:  ", dict(Counter(c.fmt for c in chunks)))
    print("  by doc type:", dict(Counter(c.doc_type for c in chunks)))

    print(f"\nEmbedding with {EMBED_MODEL} ...")
    collection = build_index(chunks)
    print(f"Stored {collection.count()} chunks in {CHROMA_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
