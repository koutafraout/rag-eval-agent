"""Project settings: paths, seed, models and thresholds. Values that differ per machine come from .env."""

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

# Step 5: LLM (any OpenAI-compatible server; local vLLM by default). Switching provider = changing .env only.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
CHAT_MODEL = os.getenv("CHAT_MODEL", "mlx-community/Qwen3-8B-4bit")
LLM_TEMPERATURE = 0.0  # no randomness, so answers are repeatable

# Step 5: agent harness and tracing
MAX_AGENT_STEPS = 6    # model calls per question; at the last one the model must answer without tools
TRACING = bool(os.getenv("LANGFUSE_PUBLIC_KEY"))   # send traces to LangFuse only if keys are set in .env

# Step 6: evaluation
EVAL_DIR = DATA_DIR / "eval"
EVAL_SET_JSONL = EVAL_DIR / "eval_set.jsonl"   # questions + expert answers + expected documents (written by hand)
EVAL_RUNS_DIR = EVAL_DIR / "runs"              # each system's answers and scores, one file per system
LANGFUSE_DATASET = "ax200-eval"                # dataset name in LangFuse
JUDGE_PASS_SCORE = 4                           # a judge score of 4 or 5 counts as a correct answer
EXPERT_RATINGS_CSV = EVAL_DIR / "expert_ratings.csv"   # Karima's own 1-5 grades, to check the judge
