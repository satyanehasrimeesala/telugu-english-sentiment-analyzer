"""Streamlit web app for Telugu-English Code-Mixed Sentiment Analysis."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.ensemble import predict_ensemble
from src.preprocess import build_model_input, compute_language_mix_ratio, normalize_text

XLMR_DIR = Path("models/xlmr")
BASELINE_PATH = Path("models/baseline.joblib")
LABELS = ("negative", "neutral", "positive")
EXAMPLES = [
    "Ee movie chala bagundi, super acting!",
    "ఈ సినిమా చాలా బోరింగ్ గా ఉంది, waste of time.",
    "Trailer okayish ga undi, let's see how the movie is.",
]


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


def get_active_model_name() -> str:
    """Return a human-readable label for whichever trained model is available."""
    if (XLMR_DIR / "config.json").exists() and BASELINE_PATH.exists():
        return "Ensemble (XLM-RoBERTa + TF-IDF Baseline)"
    if (XLMR_DIR / "config.json").exists():
        return "XLM-RoBERTa (`models/xlmr/`)"
    if BASELINE_PATH.exists():
        return "TF-IDF + Logistic Regression (`models/baseline.joblib`)"
    return "None (train baseline or XLM-R first)"


def predict_sentiment(text: str) -> Tuple[str, Dict[str, float], bool]:
    """Predict sentiment and per-label probabilities.

    Returns:
        Tuple of (predicted_label, label_probabilities, used_fallback).
    """
    if (XLMR_DIR / "config.json").exists() and BASELINE_PATH.exists():
        labels, prob_maps = predict_ensemble(
            [text], baseline_path=BASELINE_PATH, xlmr_dir=XLMR_DIR
        )
        return labels[0], prob_maps[0], False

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
        "No trained model found. Train either `models/xlmr/` or `models/baseline.joblib` first."
    )


def main() -> None:
    """Run the Streamlit sentiment analyzer interface."""
    st.set_page_config(
        page_title="Telugu-English Sentiment Analyzer",
        page_icon="💬",
        layout="centered",
    )

    with st.sidebar:
        st.header("Model Status")
        st.write(f"**Active Model:** {get_active_model_name()}")
        st.divider()
        st.subheader("Quick Examples")
        for idx, ex in enumerate(EXAMPLES):
            if st.button(f"Example {idx + 1}", key=f"ex_{idx}", use_container_width=True):
                st.session_state["input_text"] = ex

    st.title("💬 Telugu-English Code-Mixed Sentiment Analyzer")
    st.write(
        "Classify social media text mixing Telugu and English into "
        "**Positive**, **Negative**, or **Neutral** sentiment."
    )

    user_input = st.text_area(
        "Input Text",
        key="input_text",
        height=120,
        placeholder="e.g., Ee movie chala bagundi, super acting!",
    )

    if st.button("Analyze Sentiment", type="primary", use_container_width=True):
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
        col1, col2, col3 = st.columns(3)
        col1.metric("Telugu Script", f"{mix_ratio['telugu_ratio']:.0%}")
        col2.metric("Latin Script", f"{mix_ratio['latin_ratio']:.0%}")
        col3.metric("Other", f"{mix_ratio['other_ratio']:.0%}")


if __name__ == "__main__":
    main()
