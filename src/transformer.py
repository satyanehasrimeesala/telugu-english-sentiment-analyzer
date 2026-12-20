"""Fine-tuning script for xlm-roberta-base using Hugging Face Trainer."""

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.preprocess import normalize_text

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_config(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Load training hyperparameters from config.yaml."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    """Compute accuracy and macro F1 for Hugging Face Trainer."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def load_transformer_model(
    model_name: str = "xlm-roberta-base", num_labels: int = 3
) -> Tuple[Any, Any]:
    """Load a pretrained tokenizer and sequence classification model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return tokenizer, model


def fine_tune_transformer(
    config_path: Path = Path("config.yaml"),
    model_key: str = "xlmr",
    smoke_test: bool = False,
) -> Trainer:
    """Fine-tune a configured transformer on the 80/20 stratified split and save best model."""
    cfg = load_config(config_path)
    model_cfg = cfg["models"][model_key]
    df = pd.read_csv(cfg["data_path"]).dropna(subset=["text", "label"])

    if smoke_test:
        df = df.sample(n=min(50, len(df)), random_state=42)

    df["label_id"] = df["label"].astype(str).map(LABEL2ID)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label_id"],
        random_state=42,
    )

    tokenizer, model = load_transformer_model(
        model_name=model_cfg["model_name"],
        num_labels=int(cfg.get("num_labels", 3)),
    )

    max_length = int(cfg.get("max_length", 128))

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        normalized = [normalize_text(t)[0] for t in batch["text"]]
        return tokenizer(
            normalized,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    train_ds = Dataset.from_pandas(
        train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize_fn, batched=True)

    val_ds = Dataset.from_pandas(
        val_df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize_fn, batched=True)

    output_dir = Path(model_cfg["output_dir"])
    epochs = 1 if smoke_test else int(cfg.get("num_epochs", 5))
    batch_size = int(cfg.get("batch_size", 16))
    learning_rate = float(cfg.get("learning_rate", 2e-5))
    patience = int(cfg.get("early_stopping_patience", 2))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved best model and tokenizer to {output_dir}")
    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune XLM-R / IndicBERT sentiment models.")
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml"
    )
    parser.add_argument(
        "--model",
        choices=("xlmr", "indicbert", "all"),
        default="all",
        help="Which model(s) from config.yaml to fine-tune.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a 50-sample, 1-epoch smoke test.",
    )
    args = parser.parse_args()
    keys = ("xlmr", "indicbert") if args.model == "all" else (args.model,)
    for key in keys:
        fine_tune_transformer(config_path=args.config, model_key=key, smoke_test=args.smoke_test)
