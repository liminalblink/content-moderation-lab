from __future__ import annotations

from typing import Any

from moderation_lab.config import ModelConfig


def build_classifier(config: ModelConfig, num_labels: int) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(config.base_model, num_labels=num_labels)
    if config.freeze_encoder:
        base_model = getattr(model, model.base_model_prefix)
        for parameter in base_model.parameters():
            parameter.requires_grad = False
    return tokenizer, model