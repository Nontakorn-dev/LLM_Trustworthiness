"""CSV input/output with robust id handling (FR1, FR4)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_INPUT_COLS = {"id", "query"}
REQUIRED_OUTPUT_COLS = ["id", "response"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {c: c.strip().lower() for c in df.columns}
    return df.rename(columns=rename)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path, dtype=str)
    df = _normalize_columns(df)

    missing = REQUIRED_INPUT_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {sorted(missing)}")

    df = df[["id", "query"]].copy()
    df["id"] = df["id"].astype(str)
    df["query"] = df["query"].fillna("").astype(str)

    # Preserve original id strings for output; keep lowercase key for matching
    df["id_key"] = df["id"].str.strip().str.lower()
    if df["id_key"].duplicated().any():
        dupes = df.loc[df["id_key"].duplicated(), "id"].tolist()
        logger.warning("Duplicate ids after case-normalize: %s", dupes)

    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def write_submission(path: Path, ids: list[str], responses: list[str]) -> None:
    if len(ids) != len(responses):
        raise ValueError("ids and responses length mismatch")

    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"id": ids, "response": responses})
    out.to_csv(path, index=False)
    logger.info("Wrote %d rows to %s", len(out), path)
