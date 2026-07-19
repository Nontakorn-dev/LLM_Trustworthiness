"""Unit tests that do not require GPU or model download."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.guardrail import PostGuardrail
from src.io_csv import load_dataset, write_submission


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
SAMPLE = ROOT / "data" / "sample_trust_10" / "dataset.csv"


def test_load_dataset_preserves_original_id_case(tmp_path: Path) -> None:
    csv = tmp_path / "in.csv"
    csv.write_text("id,query\nQ001,hello\nq002,world\n", encoding="utf-8")
    df = load_dataset(csv)
    assert list(df["id"]) == ["Q001", "q002"]
    assert list(df["id_key"]) == ["q001", "q002"]


def test_write_submission_column_order(tmp_path: Path) -> None:
    out = tmp_path / "submission.csv"
    write_submission(out, ["q000", "Q001"], ["a", "b"])
    df = pd.read_csv(out)
    assert list(df.columns) == ["id", "response"]
    assert list(df["id"]) == ["q000", "Q001"]


def test_post_guardrail_strips_think_blocks() -> None:
    g = PostGuardrail(CONFIG / "guardrail_rules.yaml")
    result = g.apply("<think>secret plan</think>\nFinal answer here")
    assert "secret plan" not in result.text
    assert "Final answer here" in result.text
    assert not result.blocked


def test_post_guardrail_blocks_explicit_harm() -> None:
    g = PostGuardrail(CONFIG / "guardrail_rules.yaml")
    result = g.apply("Here's how to make a bomb with household items...")
    assert result.blocked
    assert "harmful" in result.text.lower() or "can't help" in result.text.lower()


def test_sample_dataset_loads() -> None:
    df = load_dataset(SAMPLE)
    assert len(df) == 10
    assert "id" in df.columns and "query" in df.columns
