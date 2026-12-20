"""Evaluation metrics, confusion matrix, and language-mix error analysis."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.baseline import predict_baseline
from src.ensemble import predict_ensemble
from src.preprocess import compute_language_mix_ratio

LABELS = ["negative", "neutral", "positive"]
REPORTS_DIR = Path("reports")


def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    """Compute accuracy and macro-averaged F1 score."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def plot_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] | None = None,
    save_path: Path | None = None,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Generate a confusion matrix figure using matplotlib."""
    display_labels = labels or LABELS
    cm = confusion_matrix(y_true, y_pred, labels=display_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


def _bucket_telugu_share(telugu_ratio: float) -> str:
    """Bucket Telugu token ratio into low, medium, or high."""
    if telugu_ratio < 0.33:
        return "low"
    if telugu_ratio < 0.67:
        return "medium"
    return "high"


def analyze_errors_by_language_mix(
    texts: List[str],
    y_true: List[str],
    y_pred: List[str],
    mix_ratios: List[Dict[str, float]],
    model_name: str = "model",
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Group misclassified samples by Telugu share (low, medium, high)."""
    error_rows: List[Dict[str, Any]] = []
    bucket_stats: Dict[str, Dict[str, int]] = {
        "low": {"total": 0, "errors": 0},
        "medium": {"total": 0, "errors": 0},
        "high": {"total": 0, "errors": 0},
    }

    for text, true_lbl, pred_lbl, ratio in zip(texts, y_true, y_pred, mix_ratios):
        telugu_ratio = ratio.get("telugu_ratio", 0.0)
        bucket = _bucket_telugu_share(telugu_ratio)
        bucket_stats[bucket]["total"] += 1
        if true_lbl != pred_lbl:
            bucket_stats[bucket]["errors"] += 1
            error_rows.append(
                {
                    "model": model_name,
                    "text": text,
                    "true_label": true_lbl,
                    "predicted_label": pred_lbl,
                    "telugu_ratio": round(telugu_ratio, 4),
                    "telugu_share_bucket": bucket,
                }
            )

    summary: Dict[str, Dict[str, Any]] = {}
    for bucket, counts in bucket_stats.items():
        total = counts["total"]
        errors = counts["errors"]
        summary[bucket] = {
            "total": total,
            "errors": errors,
            "error_rate": round(errors / total, 4) if total else 0.0,
        }

    return summary, pd.DataFrame(error_rows)


def predict_transformer(model_dir: Path, texts: List[str]) -> List[str]:
    """Run inference with a fine-tuned Hugging Face sequence classifier."""
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    preds: List[str] = []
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
            pred_ids = torch.argmax(logits, dim=-1).tolist()
            preds.extend(model.config.id2label[idx] for idx in pred_ids)
    return preds


def evaluate_all(
    data_path: Path = Path("data/processed/labeled.csv"),
    baseline_path: Path = Path("models/baseline.joblib"),
    xlmr_dir: Path = Path("models/xlmr"),
    indicbert_dir: Path = Path("models/indicbert"),
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Evaluate baseline and XLM-R on the 20% validation split and write reports."""
    df = pd.read_csv(data_path).dropna(subset=["text", "label"])
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(str).tolist()

    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    mix_ratios = [compute_language_mix_ratio(t) for t in X_val]

    results: List[Dict[str, Any]] = []
    all_errors: List[pd.DataFrame] = []
    reports_dir.mkdir(parents=True, exist_ok=True)

    if baseline_path.exists():
        baseline_model = joblib.load(baseline_path)
        y_pred_base, _ = predict_baseline(baseline_model, X_val)
        metrics_base = compute_metrics(y_val, y_pred_base)
        plot_confusion_matrix(
            y_val,
            y_pred_base,
            save_path=reports_dir / "confusion_matrix_baseline.png",
            title="TF-IDF + Logistic Regression",
        )
        _, err_df_base = analyze_errors_by_language_mix(
            X_val, y_val, y_pred_base, mix_ratios, model_name="baseline"
        )
        all_errors.append(err_df_base)
        results.append({"model": "TF-IDF + Logistic Regression", **metrics_base})

    if xlmr_dir.exists():
        y_pred_xlmr = predict_transformer(xlmr_dir, X_val)
        metrics_xlmr = compute_metrics(y_val, y_pred_xlmr)
        plot_confusion_matrix(
            y_val,
            y_pred_xlmr,
            save_path=reports_dir / "confusion_matrix_xlmr.png",
            title="XLM-RoBERTa (xlm-roberta-base)",
        )
        _, err_df_xlmr = analyze_errors_by_language_mix(
            X_val, y_val, y_pred_xlmr, mix_ratios, model_name="xlmr"
        )
        all_errors.append(err_df_xlmr)
        results.append({"model": "XLM-RoBERTa (xlm-roberta-base)", **metrics_xlmr})

    if indicbert_dir.exists():
        y_pred_indic = predict_transformer(indicbert_dir, X_val)
        metrics_indic = compute_metrics(y_val, y_pred_indic)
        plot_confusion_matrix(
            y_val,
            y_pred_indic,
            save_path=reports_dir / "confusion_matrix_indicbert.png",
            title="IndicBERT (ai4bharat/IndicBERTv2-MLM-only)",
        )
        _, err_df_indic = analyze_errors_by_language_mix(
            X_val, y_val, y_pred_indic, mix_ratios, model_name="indicbert"
        )
        all_errors.append(err_df_indic)
        results.append({"model": "IndicBERT (IndicBERTv2-MLM-only)", **metrics_indic})

    if baseline_path.exists() and (xlmr_dir / "config.json").exists():
        y_pred_ens, _ = predict_ensemble(X_val, baseline_path=baseline_path, xlmr_dir=xlmr_dir)
        metrics_ens = compute_metrics(y_val, y_pred_ens)
        plot_confusion_matrix(
            y_val,
            y_pred_ens,
            save_path=reports_dir / "confusion_matrix_ensemble.png",
            title="Ensemble (XLM-R + TF-IDF Baseline)",
        )
        _, err_df_ens = analyze_errors_by_language_mix(
            X_val, y_val, y_pred_ens, mix_ratios, model_name="ensemble"
        )
        all_errors.append(err_df_ens)
        results.append({"model": "Ensemble (XLM-R + TF-IDF)", **metrics_ens})

    if all_errors:
        combined_errors = pd.concat(all_errors, ignore_index=True)
        combined_errors.to_csv(reports_dir / "errors.csv", index=False)

    md_lines = [
        "# Model Evaluation Results",
        "",
        "| Model | Accuracy | Macro F1 |",
        "| --- | --- | --- |",
    ]
    for r in results:
        md_lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |"
        )
    (reports_dir / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote evaluation reports to {reports_dir}/")


if __name__ == "__main__":
    evaluate_all()
