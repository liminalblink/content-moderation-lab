from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from moderation_lab.config import ExperimentConfig
from moderation_lab.datasets.adapters import load_splits
from moderation_lab.models.bert import build_classifier
from moderation_lab.training.device import resolve_device
from moderation_lab.training.reporting import write_report


def run_training(config: ExperimentConfig) -> Path:
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    device = resolve_device(config.training.device)
    if not config.dataset.license or not config.dataset.attribution:
        raise ValueError("Record dataset license and attribution before running training.")
    random.seed(config.run.seed)
    np.random.seed(config.run.seed)
    train_data, validation_data = load_splits(config.dataset)
    labels = sorted(set(train_data[config.dataset.label_column]))
    label_to_id = {label: index for index, label in enumerate(labels)}
    tokenizer, model = build_classifier(config.model, len(labels))

    def compute_metrics(evaluation: object) -> dict[str, float]:
        predictions = evaluation.predictions.argmax(axis=-1)
        return {
            "accuracy": accuracy_score(evaluation.label_ids, predictions),
            "f1": f1_score(evaluation.label_ids, predictions, average="binary", zero_division=0),
            "precision": precision_score(evaluation.label_ids, predictions, average="binary", zero_division=0),
            "recall": recall_score(evaluation.label_ids, predictions, average="binary", zero_division=0),
        }

    def tokenize(batch: dict[str, list[object]]) -> dict[str, object]:
        tokenized = tokenizer(batch[config.dataset.text_column], truncation=True, max_length=config.model.max_length)
        tokenized["labels"] = [label_to_id[label] for label in batch[config.dataset.label_column]]
        return tokenized

    train_data = train_data.map(tokenize, batched=True, remove_columns=train_data.column_names)
    validation_data = validation_data.map(tokenize, batched=True, remove_columns=validation_data.column_names)
    run_id = f"{config.run.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path(config.run.output_dir) / run_id
    arguments = TrainingArguments(
        output_dir=str(Path("checkpoints") / run_id),
        learning_rate=config.training.learning_rate,
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.training.batch_size,
        num_train_epochs=config.training.epochs,
        weight_decay=config.training.weight_decay,
        fp16=config.training.fp16 and device.selected == "cuda",
        use_cpu=device.selected == "cpu",
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=config.run.seed,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_data,
        eval_dataset=validation_data,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    evaluation = trainer.evaluate()
    output = trainer.predict(validation_data)
    predicted_labels = output.predictions.argmax(axis=-1).tolist()
    probabilities = np.exp(output.predictions - output.predictions.max(axis=-1, keepdims=True))
    probabilities = (probabilities / probabilities.sum(axis=-1, keepdims=True)).tolist()
    write_report(run_dir, output.label_ids.tolist(), predicted_labels, probabilities, evaluation)
    (run_dir / "provenance.json").write_text(json.dumps({"config": config.as_dict(), "device": device.as_dict(), "label_to_id": label_to_id}, indent=2), encoding="utf-8")
    trainer.save_model(run_dir / "model")
    tokenizer.save_pretrained(run_dir / "model")
    return run_dir