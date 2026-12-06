"""Tests for writing docs/results.md (Steps 4 and 6)."""

import pandas as pd

from rag_eval_agent.report import HEADER, markdown_table, write_section


def test_markdown_table():
    df = pd.DataFrame({"metric": ["f1"], "value": [1.0]})
    assert markdown_table(df) == "| metric | value |\n|---|---|\n| f1 | 1.0 |"


def test_write_section_adds_then_replaces_only_its_own_section(tmp_path):
    path = tmp_path / "results.md"
    write_section(path, "step4", "## Step 4\nold")
    write_section(path, "step6", "## Step 6\nfirst")
    write_section(path, "step6", "## Step 6\nsecond")
    text = path.read_text()
    assert text.startswith(HEADER)
    assert "## Step 4\nold" in text and "second" in text and "first" not in text
    assert text.count("<!-- step6:start -->") == 1
