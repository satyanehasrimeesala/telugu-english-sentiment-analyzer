"""TF-IDF + Logistic Regression baseline model for sentiment classification."""

from typing import Any, List, Tuple


def build_baseline_pipeline() -> Any:
    """Build a scikit-learn TF-IDF + Logistic Regression pipeline.

    Returns:
        Configured scikit-learn Pipeline.
    """
    # TODO: Configure TfidfVectorizer (word/char n-grams) and LogisticRegression.
    raise NotImplementedError("Baseline pipeline not implemented yet.")


def train_baseline(texts: List[str], labels: List[str]) -> Any:
    """Train the TF-IDF + Logistic Regression baseline on labeled data.

    Args:
        texts: List of preprocessed text samples.
        labels: Corresponding sentiment labels.

    Returns:
        Trained pipeline.
    """
    # TODO: Fit pipeline and return trained model.
    raise NotImplementedError("Baseline training not implemented yet.")


def predict_baseline(model: Any, texts: List[str]) -> Tuple[List[str], List[float]]:
    """Predict sentiment labels and confidence scores using the baseline model.

    Args:
        model: Trained baseline pipeline.
        texts: List of preprocessed text samples.

    Returns:
        Tuple of (predicted_labels, confidence_scores).
    """
    # TODO: Run predict and predict_proba to return labels and max probabilities.
    raise NotImplementedError("Baseline prediction not implemented yet.")
