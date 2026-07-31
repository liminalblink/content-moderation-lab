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
        for split in (config.train_split, config.validation_split):
            if split not in dataset:
                raise ValueError(f"The selected dataset does not provide the '{split}' split.")
    else:
        raise ValueError(f"Unsupported dataset adapter: {config.adapter}")

    if not isinstance(dataset, DatasetDict):
        raise TypeError("Dataset loader did not return named splits.")
    for column in (config.text_column, config.label_column):
        if column not in dataset[config.train_split].column_names:
            raise ValueError(f"Missing required dataset column: {column}")
    train_data = dataset[config.train_split]
    validation_data = dataset[config.validation_split]
    if config.max_train_samples:
        train_data = train_data.select(range(min(config.max_train_samples, len(train_data))))
    if config.max_validation_samples:
        validation_data = validation_data.select(range(min(config.max_validation_samples, len(validation_data))))
    return train_data, validation_data