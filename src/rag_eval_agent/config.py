"""Project settings: paths and the random seed. Model settings are added in Step 5."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DOCS_DIR = RAW_DIR / "docs"                      # generated documents (.md and .pdf)
GROUND_TRUTH_CSV = RAW_DIR / "ground_truth.csv"      # one row per document: type and part
PART_MENTIONS_CSV = RAW_DIR / "part_mentions.csv"    # one row per part name written in a document

SEED = 42  # fixed, so data and results are reproducible
