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

# Step 4: classical ML
PARTS_REGISTRY_JSON = PROCESSED_DIR / "parts_registry.json"   # canonical part -> aliases and documents
RESULTS_MD = PROJECT_ROOT / "docs" / "results.md"             # metrics from Steps 4 and 6
MATCH_THRESHOLD = 85   # two part names with the same number match if their words are at least this similar (0-100)
CV_FOLDS = 4           # cross-validation rounds for the classifier (the smallest class, NCR, has only 4 documents)
