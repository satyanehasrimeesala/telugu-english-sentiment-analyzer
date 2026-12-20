"""Data loading and schema validation utilities for Telugu-English sentiment data."""

from pathlib import Path
from typing import Tuple

import pandas as pd

REQUIRED_COLUMNS = ("text", "label")
VALID_LABELS = ("positive", "negative", "neutral")


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset from disk.

    Args:
        file_path: Path to the CSV file.

    Returns:
        Loaded DataFrame.
    """
    # TODO: Add encoding handling, error logging, and empty-file checks.
    return pd.read_csv(file_path)


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    """Validate that the DataFrame has required columns and valid sentiment labels.

    Args:
        df: Input DataFrame to validate.

    Returns:
        Tuple of (is_valid, list_of_error_messages).
    """
    # TODO: Implement full schema, null-value, and label-set validation.
    errors: list[str] = []
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    return len(errors) == 0, errors
