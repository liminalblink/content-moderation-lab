from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunConfig:
    name: str
    seed: int = 42
    output_dir: str = "reports/runs"


@dataclass
class DatasetConfig:
    adapter: str
    train_path: str | None = None
    validation_path: str | None = None
    dataset_name: str | None = None
    dataset_config: str | None = None
    train_split: str = "train"
    validation_split: str = "validation"
    max_train_samples: int | None = None
    max_validation_samples: int | None = None
    text_column: str = "text"
    label_column: str = "label"
    license: str = ""
    attribution: str = ""


@dataclass
class ModelConfig:
    base_model: str
    max_length: int = 256
    freeze_encoder: bool = False


@dataclass
class TrainingConfig:
    device: str = "auto"
    learning_rate: float = 2e-5
    batch_size: int = 16
    epochs: int = 3
    weight_decay: float = 0.01
    fp16: bool = True


@dataclass
class ExperimentConfig:
    run: RunConfig
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    sweep: dict[str, list[Any]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExperimentConfig(
        run=RunConfig(**raw["run"]),
        dataset=DatasetConfig(**raw["dataset"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        sweep=raw.get("sweep", {}),
    )