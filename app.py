"""Streamlit web app for Telugu-English Code-Mixed Sentiment Analysis."""

import streamlit as st

from src.preprocess import compute_language_mix_ratio, normalize_text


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

        # TODO: Load trained model (baseline or transformer) and run inference.
        st.info("Model inference is not wired up yet (scaffold only).")
        st.write("**Normalized text:**", cleaned_text)
        st.write("**Language mix ratio:**", mix_ratio)
        st.metric(label="Predicted Sentiment", value="TBD")
        st.metric(label="Confidence Score", value="0.00%")


if __name__ == "__main__":
    main()
