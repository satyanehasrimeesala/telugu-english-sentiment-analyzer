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

An end-to-end NLP pipeline and interactive Streamlit web application for classifying sentiment (**positive**, **negative**, **neutral**) in social media text that mixes Telugu and English (e.g., *"Ee movie chala bagundi, super acting!"* or *"ఈ movie చాలా super"*).

## Problem Statement

Telugu-English code-mixed social media text combines multiple languages, scripts (Telugu and Latin/Romanized), and informal conventions in the same message. Romanized Telugu is not standardized: vowels and consonants are frequently elongated or shortened, and spelling/transliteration variations create a large, unstable vocabulary. Sarcasm, emojis/emoticons, and context-dependent polarity further complicate sentiment classification, while annotated Telugu-English datasets remain scarce compared to high-resource languages.

This project builds a controlled 3-class sentiment analyzer (**positive**, **negative**, **neutral**) comparing a character n-gram (2–5) **TF-IDF + Logistic Regression** baseline against fine-tuned **XLM-RoBERTa (`xlm-roberta-base`)** on the same 80/20 stratified split, with language-mix error analysis.

## Key Features

- **Token-Level Language-Mix Detection** (`src/preprocess.py`): Classifies tokens into Telugu script (`\u0C00-\u0C7F`), Latin script, or other, and computes per-sample language-mix ratios.
- **Interactive Labeling Tool** (`src/label_app.py`): Streamlit app that loads `data/raw/comments.csv`, skips already-labeled rows, and saves annotations to `data/processed/labeled.csv`.
- **TF-IDF + Logistic Regression Baseline** (`src/baseline.py`): Character n-gram (`2–5`) TF-IDF + Logistic Regression trained on an 80/20 stratified split.
- **XLM-RoBERTa Fine-Tuning** (`src/transformer.py`): Hugging Face `Trainer` with early stopping, epoch-level logging, and `config.yaml` hyperparameter management.
- **Evaluation & Error Analysis** (`src/evaluate.py`): Accuracy, macro F1, confusion matrices, and error rates grouped by Telugu share (`low`, `medium`, `high`).
- **Interactive Local Host** (`app.py`): Streamlit UI with live sentiment prediction, per-label confidence bars, and language-mix ratio breakdown.

## Quickstart (Local Host)

```powershell
# 1. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest -v

# 4. Launch the labeling app (optional, for annotating raw data)
streamlit run src/label_app.py

# 5. Train baseline & XLM-R (once data/processed/labeled.csv is ready)
python -m src.baseline
python -m src.transformer

# 6. Evaluate both models
python -m src.evaluate

# 7. Launch the local Streamlit app (http://localhost:8501)
streamlit run app.py
# Or double-click start_app.bat in the project root
```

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
│   ├── label_app.py    # Streamlit annotation UI
│   ├── baseline.py     # TF-IDF + Logistic Regression baseline
│   ├── transformer.py  # XLM-R fine-tuning with Hugging Face Trainer
│   └── evaluate.py     # Metrics, confusion matrix, error analysis
├── tests/              # Unit tests (pytest)
├── app.py              # Streamlit local host & Spaces inference app
├── config.yaml         # Transformer hyperparameters
├── DEPLOY.md           # Hugging Face Spaces deployment guide
├── PROGRESS.md         # Session-by-session project tracker
└── requirements.txt    # Pinned dependencies
```

## Results

| Model | Accuracy | Macro F1 | Notes |
| --- | --- | --- | --- |
| TF-IDF (char 2–5) + Logistic Regression | 80.52% | 78.60% | Baseline on 19,868 CMTET rows (80/20 split, emoji + hashtag features) |
| XLM-RoBERTa (`xlm-roberta-base`) | TBD | TBD | Fine-tuned (run `python -m src.transformer`) |
| Ensemble (XLM-R + TF-IDF) | TBD | TBD | Weighted soft voting (`src/ensemble.py`) |

## Literature & References

Key findings from IEEE & related Telugu-English / Dravidian code-mixed sentiment studies:
- **Suraj et al. (2024, IEEE DELCON):** *Sentiment Analysis in Code-Mixed Telugu-English Text (CMTET) Using Deep Learning Techniques* — reported 79.72% accuracy using normalized BERT.
- **Vijaychandra et al. (2025, IEEE ICSSS):** *Sentiment Analysis of Telugu-English Code Mixed Social Media Text Using Hybrid Deep Learning Models* — compared TF-IDF classical models, BiLSTM, IndicBERT, and ensembles on 19,868 YouTube comments/tweets.
- **Kusampudi et al. (2021, RANLP):** *Sentiment Analysis in Code-Mixed Telugu-English Text with Unsupervised Data Normalization* — showed unsupervised normalization improved accuracy by 2.53 percentage points (to 80.22%).
- **Reddy (2026, IJISRT):** Controlled comparison of Character TF-IDF + Logistic Regression vs. XLM-R on CMTET (macro-F1: 79.56% vs. 79.98%), showing character n-grams are a strong baseline.

## Demo

Live Demo: [Coming Soon](#) (see [DEPLOY.md](DEPLOY.md) for Hugging Face Spaces instructions).
