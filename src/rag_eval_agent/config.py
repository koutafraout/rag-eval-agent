"""Project settings: paths, the random seed and the embedding model. Chat-model settings are added in Step 5."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")   # read settings from .env, if it exists

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DOCS_DIR = RAW_DIR / "docs"                      # generated documents (.md and .pdf)
GROUND_TRUTH_CSV = RAW_DIR / "ground_truth.csv"      # one row per document: type and part
PART_MENTIONS_CSV = RAW_DIR / "part_mentions.csv"    # one row per part name written in a document

PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = PROCESSED_DIR / "chroma"                # vector database on disk (git-ignored)
CHROMA_COLLECTION = "chunks"                         # like a table name in a database

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = 5                                            # how many chunks a search returns

SEED = 42  # fixed, so data and results are reproducible
