"""Streamlit web app for Telugu-English Code-Mixed Sentiment Analysis."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocess import compute_language_mix_ratio, normalize_text

XLMR_DIR = Path("models/xlmr")
BASELINE_PATH = Path("models/baseline.joblib")
LABELS = ("negative", "neutral", "positive")


@st.cache_resource
def load_xlmr(model_dir: Path):
    """Load and cache the fine-tuned XLM-R model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    return tokenizer, model


@st.cache_resource
def load_baseline(model_path: Path):
    """Load and cache the TF-IDF + Logistic Regression baseline."""
    return joblib.load(model_path)


def predict_sentiment(text: str) -> Tuple[str, Dict[str, float], bool]:
    """Predict sentiment and per-label probabilities.

    Returns:
        Tuple of (predicted_label, label_probabilities, used_fallback).
    """
    if (XLMR_DIR / "config.json").exists():
        tokenizer, model = load_xlmr(XLMR_DIR)
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        id2label = model.config.id2label
        prob_map = {id2label[i]: float(probs[i]) for i in range(len(probs))}
        pred_label = max(prob_map, key=prob_map.get)
        return pred_label, prob_map, False

    if BASELINE_PATH.exists():
        baseline = load_baseline(BASELINE_PATH)
        probs = baseline.predict_proba([text])[0]
        classes = list(baseline.classes_)
        prob_map = {str(cls): float(p) for cls, p in zip(classes, probs)}
        pred_label = max(prob_map, key=prob_map.get)
        return pred_label, prob_map, True

    raise FileNotFoundError(
        "No trained model found. Train either models/xlmr/ or models/baseline.joblib first."
    )


def main() -> None:
    """Run the Streamlit sentiment analyzer interface."""
    st.set_page_config(
        page_title="Telugu-English Sentiment Analyzer",
        page_icon="💬",
        layout="centered",
    )
    st.title("Telugu-English Code-Mixed Sentiment Analyzer")
    st.write(
        "Enter social media text mixing Telugu and English "
        "(e.g., *'Ee movie chala bagundi, super acting!'*)."
    )

    user_input = st.text_area("Input Text", height=120)

    if st.button("Analyze Sentiment"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
            return

        cleaned_text, _ = normalize_text(user_input)
        mix_ratio = compute_language_mix_ratio(cleaned_text)

        try:
            pred_label, prob_map, used_fallback = predict_sentiment(cleaned_text)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return

        if used_fallback:
            st.info(
                "Using the TF-IDF + Logistic Regression baseline fallback "
                "(`models/xlmr/` not found)."
            )

        st.metric(label="Predicted Sentiment", value=pred_label.capitalize())

        st.subheader("Confidence per Label")
        for lbl in LABELS:
            score = prob_map.get(lbl, 0.0)
            st.write(f"**{lbl.capitalize()}**: {score:.1%}")
            st.progress(min(max(score, 0.0), 1.0))

        st.subheader("Language Mix Ratio")
        st.json(mix_ratio)


if __name__ == "__main__":
    main()
