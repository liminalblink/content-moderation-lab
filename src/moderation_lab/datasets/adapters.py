from __future__ import annotations

from typing import Any

from moderation_lab.config import DatasetConfig


def load_splits(config: DatasetConfig) -> tuple[Any, Any]:
    from datasets import DatasetDict, load_dataset

    if config.adapter == "csv":
        if not config.train_path or not config.validation_path:
            raise ValueError("CSV datasets require train_path and validation_path.")
        dataset = load_dataset("csv", data_files={"train": config.train_path, "validation": config.validation_path})
    elif config.adapter == "huggingface":
        if not config.dataset_name:
            raise ValueError("Hugging Face datasets require dataset_name.")
        dataset = load_dataset(config.dataset_name, config.dataset_config)
        if "validation" not in dataset:
            raise ValueError("The selected dataset must provide a validation split.")
    else:
        raise ValueError(f"Unsupported dataset adapter: {config.adapter}")

    if not isinstance(dataset, DatasetDict):
        raise TypeError("Dataset loader did not return named splits.")
    for column in (config.text_column, config.label_column):
        if column not in dataset["train"].column_names:
            raise ValueError(f"Missing required dataset column: {column}")
    return dataset["train"], dataset["validation"]