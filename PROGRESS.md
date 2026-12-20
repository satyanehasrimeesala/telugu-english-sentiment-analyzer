# Project Progress — Telugu-English Code-Mixed Sentiment Analyzer

> **Session Rule:** Read this file at the start of every session before doing anything else, and update it at the end of every task.

## Current Stage
**Stage 3: Baseline Trained & Evaluated (19,868 CMTET rows)**

## What's Done
- Created project directory structure: `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `tests/`
- Added `.gitignore` (ignoring `data/raw/*` and model weights) and `requirements.txt`
- Created `README.md` with placeholders for problem statement, dataset, results, and demo link
- Created module stubs with docstrings and type hints in:
  - `src/data_loader.py`
  - `src/preprocess.py` (with working `detect_token_language` and `compute_language_mix_ratio`)
  - `src/baseline.py`
  - `src/transformer.py`
  - `src/evaluate.py`
- Created `app.py` (Streamlit UI scaffold)
- Created `tests/test_preprocess.py` with 3 `pytest` tests for `compute_language_mix_ratio`
- Initialized Git repository and made the initial commit
- Created `src/collect_reddit.py` and `data/raw/comments.csv` (header only; unauthenticated Reddit `.json` returned `HTTP 403: Blocked`)
- Created `src/label_app.py` (Streamlit labeling UI with progress counter, `positive`/`negative`/`neutral` buttons, save-to-CSV, and skip-already-labeled logic)
- Created `tests/test_label_app.py` with `pytest` tests for save and skip logic
- Implemented `src/baseline.py` (char n-gram 2–5 TF-IDF + Logistic Regression, 80/20 stratified split, accuracy & macro F1 reporting, saves to `models/baseline.joblib`)
- Created `config.yaml` and implemented `src/transformer.py` (fine-tunes `xlm-roberta-base` with Hugging Face `Trainer`, early stopping, epoch logging, best model saved to `models/xlmr/`, `--smoke-test` flag for 50 samples)
- Implemented `src/evaluate.py` (accuracy, macro F1, confusion matrices, language-mix error analysis to `reports/errors.csv`, comparison table to `reports/results.md`)
- Updated `app.py` with XLM-R inference, TF-IDF baseline fallback with user notice, per-label confidence bars, and language-mix ratio display
- Prepared Hugging Face Spaces deployment: added Spaces YAML header to `README.md`, pinned `requirements.txt`, and created `DEPLOY.md`
- Updated `README.md` Problem Statement and Literature & References with IEEE/Elicit AI findings (Suraj et al. 2024, Vijaychandra et al. 2025, Kusampudi et al. 2021, Reddy 2026)
- Polished `README.md` (added Quickstart, Key Features, and Project Structure) and enhanced `app.py` (added sidebar with model status, quick example buttons, and 3-column language-mix metrics)
- Updated `config.yaml`, `src/transformer.py`, and `src/evaluate.py` to support both `xlm-roberta-base` (`models/xlmr/`) and `ai4bharat/IndicBERTv2-MLM-only` (`models/indicbert/`)
- Added `src/ensemble.py` (weighted soft voting between XLM-R and TF-IDF baseline) and wired it into `src/evaluate.py` and `app.py`
- Added multimodal support in `src/multimodal.py` and `app.py` (Image OCR via EasyOCR, Audio/Voice & Video transcription via faster-whisper + ffmpeg)

## What's Next
1. Create a Python virtual environment (`.venv`), install `requirements.txt`, and run `pytest -v`.
2. Collect raw Telugu-English code-mixed social media text into `data/raw/` and define a consistent labeling guide.
3. Implement emoji extraction in `src/preprocess.py` and full schema/label validation in `src/data_loader.py`.
4. Implement and evaluate the TF-IDF + Logistic Regression baseline (`src/baseline.py`, `src/evaluate.py`).
5. Fine-tune XLM-R or IndicBERT (`src/transformer.py`) and wire inference into `app.py`.

## Key Decisions
- **Label Definitions:** 3-class sentiment classification — `positive`, `negative`, `neutral` (exact edge-case rules to be finalized in the labeling guide).
- **Model Choice:**
  - Baseline: TF-IDF + Logistic Regression (`src/baseline.py`)
  - Primary Transformer: `xlm-roberta-base` or `ai4bharat/IndicBERTv2-MLM-only` (`src/transformer.py`) — final choice TBD based on validation macro F1.
- **Dataset Size:** TBD (target size and train/val/test split to be decided after initial data collection).

## Open Questions
- Which platform(s) will raw comments/posts be collected from (e.g., YouTube, X/Twitter, Reddit)?
- Will Romanized Telugu (e.g., *"chala bagundi"*) and Telugu script (*"చాలా బాగుంది"*) both be included in the dataset?
- How should sarcasm or mixed-sentiment sentences be labeled (e.g., `neutral` or dominant polarity)?
