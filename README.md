---
title: Telugu-English Code-Mixed Sentiment Analyzer
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# Telugu-English Code-Mixed Sentiment Analyzer

A sentiment analysis pipeline for classifying social media text that mixes Telugu and English (e.g., *"Ee movie chala bagundi, super acting!"*) into **positive**, **negative**, or **neutral** sentiment.

## Problem Statement

<!-- TODO: Describe the challenges of low-resource, code-mixed Telugu-English social media text (transliteration, mixed scripts, informal slang, class imbalance). -->

## Dataset

<!-- TODO: Document data sources, collection methodology, labeling guidelines, class distribution, and train/val/test split sizes. -->

## Project Structure

```text
telugu-english-sentiment-analyzer/
├── data/
│   ├── raw/            # Original collected text (never edited)
│   └── processed/      # Cleaned and labeled data
├── notebooks/          # Exploratory data analysis
├── src/
│   ├── data_loader.py  # Load and validate CSV data
│   ├── preprocess.py   # Text normalization & language mix detection
│   ├── baseline.py     # TF-IDF + Logistic Regression baseline
│   ├── transformer.py  # XLM-R / IndicBERT fine-tuning
│   └── evaluate.py     # Metrics, confusion matrix, error analysis
├── tests/              # Unit tests (pytest)
├── app.py              # Streamlit inference app
├── requirements.txt
└── README.md
```

## Results

<!-- TODO: Add macro F1, accuracy, and per-language-mix error analysis comparing the TF-IDF baseline against fine-tuned XLM-R / IndicBERT. -->

| Model | Accuracy | Macro F1 | Notes |
| --- | --- | --- | --- |
| TF-IDF + Logistic Regression | TBD | TBD | Baseline |
| XLM-R / IndicBERT | TBD | TBD | Fine-tuned |

## Demo

<!-- TODO: Add link to deployed Hugging Face Spaces / Streamlit demo. -->
Live Demo: [Coming Soon](#)
