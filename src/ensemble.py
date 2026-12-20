"""Weighted soft-voting ensemble combining TF-IDF baseline and XLM-RoBERTa."""

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ("negative", "neutral", "positive")


def predict_ensemble(
    texts: List[str],
    baseline_path: Path = Path("models/baseline.joblib"),
    xlmr_dir: Path = Path("models/xlmr"),
    xlmr_weight: float = 0.65,
    baseline_weight: float = 0.35,
) -> Tuple[List[str], List[Dict[str, float]]]:
    """Combine predicted class probabilities from baseline and XLM-R via soft voting."""
    baseline = joblib.load(baseline_path)
    base_probs = baseline.predict_proba(texts)
    base_classes = [str(c) for c in baseline.classes_]

    tokenizer = AutoTokenizer.from_pretrained(str(xlmr_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(xlmr_dir))
    model.eval()

    xlmr_prob_maps: List[Dict[str, float]] = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).tolist()
            for row_probs in probs:
                xlmr_prob_maps.append(
                    {model.config.id2label[j]: float(row_probs[j]) for j in range(len(row_probs))}
                )

    pred_labels: List[str] = []
    combined_maps: List[Dict[str, float]] = []
    total_w = xlmr_weight + baseline_weight

    for idx, x_map in enumerate(xlmr_prob_maps):
        b_map = {base_classes[j]: float(base_probs[idx][j]) for j in range(len(base_classes))}
        merged = {
            lbl: (xlmr_weight * x_map.get(lbl, 0.0) + baseline_weight * b_map.get(lbl, 0.0))
            / total_w
            for lbl in LABELS
        }
        combined_maps.append(merged)
        pred_labels.append(max(merged, key=merged.get))

    return pred_labels, combined_maps
