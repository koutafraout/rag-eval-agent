"""Step 3: read documents (.md and .pdf), split them into section chunks with metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pypdf import PdfReader

from rag_eval_agent.config import CHROMA_COLLECTION, CHROMA_DIR, EMBED_MODEL
from rag_eval_agent.synthetic_docs import ID_PREFIX

DOC_TYPE_BY_PREFIX = {prefix: doc_type for doc_type, prefix in ID_PREFIX.items()}  # "TR" -> "test_report"

# Three ways a part name is written. A part number has 1-2 digits, so IDs like NCR-001 or MSN 0012 don't match.
PART_PATTERNS = (
    re.compile(r"\b[A-Z]{3}[- ]\d{1,2}\b"),                  # code:  HPV-7, HPV 07
    re.compile(r"\b(?:[A-Z][a-z]+ ){2,3}\d{1,2}\b"),         # name:  Hydraulic Pump Valve 7
    re.compile(r"\b(?:[a-z]+\.? ){2,3}#\d{1,2}\b"),          # short: hyd. pump valve #7
)


@dataclass(frozen=True)
class Chunk:
    """One section of one document, ready to embed."""

    chunk_id: str      # e.g. "NCR-001#root-cause"
    doc_id: str
    doc_type: str
    section: str
    text: str          # document title + section heading + section body
    file: str
    fmt: str           # "md" or "pdf"
    mentions: tuple[str, ...] = ()   # part names as written in the text, e.g. ("HPV-7", "hyd. pump valve #7")


def find_part_mentions(text: str) -> tuple[str, ...]:
    """Return every part name in the text, in order of appearance, each spelling once."""
    found = sorted((m.start(), m.group()) for pattern in PART_PATTERNS for m in pattern.finditer(text))
    return tuple(dict.fromkeys(name for _, name in found))


def pdf_text_to_markdown(raw: str) -> str:
    """Rebuild Markdown headings from PDF text, whose blocks are split by blank lines.

    Block 1 is the title, block 2 the header lines (ID, date, ...), every later block starts with its heading.
    """
    blocks = [b.strip() for b in raw.replace("\n \n", "\n\n").split("\n\n") if b.strip()]
    out = [f"# {blocks[0]}", blocks[1]]
    out += [f"## {block}" for block in blocks[2:]]
    return "\n\n".join(out) + "\n"


def read_document(path: Path) -> str:
    """Return the document text as Markdown, whatever the file format."""
    if path.suffix == ".pdf":
        raw = "\n".join(page.extract_text() for page in PdfReader(path).pages)
        return pdf_text_to_markdown(raw)
    return path.read_text(encoding="utf-8")


def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Split Markdown into (title, [(section name, body), ...]); the lines under the title become 'header'."""
    title, current, sections = "", "header", {}
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            current = line[3:].strip()
        elif line.strip():
            sections.setdefault(current, []).append(line.strip())
    return title, [(name, "\n".join(lines)) for name, lines in sections.items()]


def slug(text: str) -> str:
    """Turn a section name into a short ID part: 'Root cause' -> 'root-cause'."""
    return "-".join(text.lower().split())


def chunk_document(path: Path) -> list[Chunk]:
    """Read one file and return one chunk per section."""
    doc_id = path.stem                                   # file name without extension, e.g. "TR-003"
    doc_type = DOC_TYPE_BY_PREFIX[doc_id.split("-")[0]]
    title, sections = split_sections(read_document(path))
    chunks = []
    for name, body in sections:
        text = f"{title}\n{name}\n{body}"
        chunks.append(Chunk(f"{doc_id}#{slug(name)}", doc_id, doc_type, name, text,
                            path.name, path.suffix.lstrip("."), find_part_mentions(text)))
    return chunks


def chunk_folder(folder: Path) -> list[Chunk]:
    """Chunk every .md and .pdf file in a folder, in file-name order."""
    files = sorted(p for p in folder.iterdir() if p.suffix in {".md", ".pdf"})
    return [chunk for path in files for chunk in chunk_document(path)]


def chunk_metadata(chunk: Chunk) -> dict[str, str]:
    """Return the labels stored next to each chunk in Chroma (values must be plain strings or numbers)."""
    return {"doc_id": chunk.doc_id, "doc_type": chunk.doc_type, "section": chunk.section,
            "file": chunk.file, "fmt": chunk.fmt, "mentions": "; ".join(chunk.mentions)}


def get_collection(reset: bool = False) -> chromadb.Collection:
    """Open the Chroma collection on disk; with reset=True, delete it first and start empty."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset and CHROMA_COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(CHROMA_COLLECTION)
    embedder = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL, normalize_embeddings=True)
    return client.get_or_create_collection(CHROMA_COLLECTION, embedding_function=embedder,
                                           configuration={"hnsw": {"space": "cosine"}})


def build_index(chunks: list[Chunk]) -> chromadb.Collection:
    """Embed all chunks and store them with their metadata in a fresh collection."""
    collection = get_collection(reset=True)
    collection.add(ids=[c.chunk_id for c in chunks],
                   documents=[c.text for c in chunks],
                   metadatas=[chunk_metadata(c) for c in chunks])
    return collection
