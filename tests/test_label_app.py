"""Unit tests for save and skip logic in src/label_app.py."""

from pathlib import Path

import pandas as pd

from src.label_app import (
    get_unlabeled_comments,
    load_labeled_ids,
    save_label,
)


def test_save_label_creates_and_appends(tmp_path: Path) -> None:
    """save_label creates labeled.csv with header and appends subsequent rows."""
    labeled_path = tmp_path / "labeled.csv"

    save_label(labeled_path, "1", "Ee movie chala bagundi", "reddit", "positive")
    save_label(labeled_path, "2", "Boring movie", "reddit", "negative")

    df = pd.read_csv(labeled_path, dtype=str)
    assert len(df) == 2
    assert list(df["id"]) == ["1", "2"]
    assert list(df["label"]) == ["positive", "negative"]


def test_get_unlabeled_comments_skips_labeled_ids(tmp_path: Path) -> None:
    """Already-labeled row IDs are skipped when loading unlabeled comments."""
    raw_df = pd.DataFrame(
        [
            {"id": "1", "text": "Super acting!", "source": "reddit"},
            {"id": "2", "text": "Worst movie", "source": "reddit"},
            {"id": "3", "text": "Okayish", "source": "reddit"},
        ]
    )
    labeled_path = tmp_path / "labeled.csv"
    save_label(labeled_path, "1", "Super acting!", "reddit", "positive")
    save_label(labeled_path, "3", "Okayish", "reddit", "neutral")

    labeled_ids = load_labeled_ids(labeled_path)
    remaining = get_unlabeled_comments(raw_df, labeled_ids)

    assert list(remaining["id"]) == ["2"]
    assert remaining.iloc[0]["text"] == "Worst movie"
