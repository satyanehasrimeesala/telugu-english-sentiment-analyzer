"""TF-IDF + Logistic Regression baseline model for sentiment classification."""

from pathlib import Path
from typing import Any, List, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import build_model_input

DEFAULT_DATA_PATH = Path("data/processed/labeled.csv")
DEFAULT_MODEL_PATH = Path("models/baseline.joblib")


def build_baseline_pipeline() -> Pipeline:
    """Build a scikit-learn TF-IDF (char n-grams 2-5) + Logistic Regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_baseline(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Train the TF-IDF + Logistic Regression baseline on labeled.csv (80/20 split).

    Prints accuracy and macro F1 on the 20% validation split and saves the
    trained pipeline to ``model_path``.
    """
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"])

    X = [build_model_input(t) for t in df["text"].astype(str)]
    y = df["label"].astype(str).tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_baseline_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")

    print(f"Validation Accuracy: {acc:.4f}")
    print(f"Validation Macro F1: {macro_f1:.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved baseline model to {model_path}")

    return pipeline


def predict_baseline(model: Any, texts: List[str]) -> Tuple[List[str], List[float]]:
    """Predict sentiment labels and confidence scores using the baseline model.

    Args:
        model: Trained baseline pipeline.
        texts: List of input text samples.

    Returns:
        Tuple of (predicted_labels, confidence_scores).
    """
    labels = model.predict(texts).tolist()
    probs = model.predict_proba(texts).max(axis=1).tolist()
    return labels, probs


if __name__ == "__main__":
    train_baseline()
