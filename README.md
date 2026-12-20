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

Telugu-English code-mixed social media text combines multiple languages, scripts (Telugu and Latin/Romanized), and informal conventions in the same message. Romanized Telugu is not standardized: vowels and consonants are frequently elongated or shortened, and spelling/transliteration variations create a large, unstable vocabulary. Sarcasm, emojis/emoticons, and context-dependent polarity further complicate sentiment classification, while annotated Telugu-English datasets remain scarce compared to high-resource languages.

This project builds an end-to-end 3-class sentiment analyzer (**positive**, **negative**, **neutral**) that compares a character n-gram (2–5) **TF-IDF + Logistic Regression** baseline against fine-tuned **XLM-RoBERTa (`xlm-roberta-base`)** on the same stratified split, with language-mix error analysis.

## Literature & References

Key findings from IEEE & related Telugu-English / Dravidian code-mixed sentiment studies:
- **Suraj et al. (2024, IEEE DELCON):** *Sentiment Analysis in Code-Mixed Telugu-English Text (CMTET) Using Deep Learning Techniques* — reported 79.72% accuracy using normalized BERT.
- **Vijaychandra et al. (2025, IEEE ICSSS):** *Sentiment Analysis of Telugu-English Code Mixed Social Media Text Using Hybrid Deep Learning Models* — compared TF-IDF classical models, BiLSTM, IndicBERT, and ensembles on 19,868 YouTube comments/tweets.
- **Kusampudi et al. (2021, RANLP):** *Sentiment Analysis in Code-Mixed Telugu-English Text with Unsupervised Data Normalization* — showed unsupervised normalization improved accuracy by 2.53 percentage points (to 80.22%).
- **Reddy (2026, IJISRT):** Controlled comparison of Character TF-IDF + Logistic Regression vs. XLM-R on CMTET (macro-F1: 79.56% vs. 79.98%), showing character n-grams are a strong baseline.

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
