"""Streamlit labeling app for Telugu-English code-mixed sentiment data."""

from pathlib import Path
from typing import Set

import pandas as pd
import streamlit as st

RAW_PATH = Path("data/raw/comments.csv")
LABELED_PATH = Path("data/processed/labeled.csv")
LABELED_COLUMNS = ["id", "text", "source", "label"]


def load_raw_comments(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load raw comments CSV."""
    if not raw_path.exists():
        return pd.DataFrame(columns=["id", "text", "source"])
    return pd.read_csv(raw_path, dtype={"id": str, "text": str, "source": str})


def load_labeled_ids(labeled_path: Path = LABELED_PATH) -> Set[str]:
    """Return the set of row IDs already present in the labeled CSV."""
    if not labeled_path.exists():
        return set()
    df = pd.read_csv(labeled_path, dtype={"id": str})
    if "id" not in df.columns:
        return set()
    return set(df["id"].dropna().astype(str))


def get_unlabeled_comments(
    raw_df: pd.DataFrame, labeled_ids: Set[str]
) -> pd.DataFrame:
    """Filter out rows whose IDs have already been labeled."""
    if raw_df.empty:
        return raw_df
    mask = ~raw_df["id"].astype(str).isin(labeled_ids)
    return raw_df.loc[mask].reset_index(drop=True)


def save_label(
    labeled_path: Path,
    row_id: str,
    text: str,
    source: str,
    label: str,
) -> None:
    """Append a single labeled row to the processed CSV."""
    labeled_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame(
        [{"id": str(row_id), "text": text, "source": source, "label": label}],
        columns=LABELED_COLUMNS,
    )
    write_header = not labeled_path.exists()
    new_row.to_csv(labeled_path, mode="a", header=write_header, index=False)


def main() -> None:
    """Run the Streamlit sentiment labeling interface."""
    st.set_page_config(
        page_title="Telugu-English Sentiment Labeler",
        page_icon="🏷️",
        layout="centered",
    )
    st.title("Telugu-English Sentiment Labeler")

    raw_df = load_raw_comments(RAW_PATH)
    if raw_df.empty:
        st.warning(f"No rows found in `{RAW_PATH}`. Add raw comments first.")
        return

    labeled_ids = load_labeled_ids(LABELED_PATH)
    unlabeled_df = get_unlabeled_comments(raw_df, labeled_ids)

    total_count = len(raw_df)
    labeled_count = total_count - len(unlabeled_df)
    st.progress(labeled_count / total_count if total_count else 0.0)
    st.caption(f"Progress: {labeled_count} / {total_count} labeled")

    if unlabeled_df.empty:
        st.success("All rows have been labeled!")
        return

    current = unlabeled_df.iloc[0]
    st.caption(f"ID: `{current['id']}` | Source: `{current.get('source', '')}`")
    st.markdown(f"### {current['text']}")

    col1, col2, col3 = st.columns(3)
    for col, sentiment in zip((col1, col2, col3), ("positive", "negative", "neutral")):
        if col.button(sentiment.capitalize(), use_container_width=True):
            save_label(
                LABELED_PATH,
                row_id=str(current["id"]),
                text=str(current["text"]),
                source=str(current.get("source", "")),
                label=sentiment,
            )
            st.rerun()


if __name__ == "__main__":
    main()
