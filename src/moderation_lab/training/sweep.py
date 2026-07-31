from __future__ import annotations

from copy import deepcopy
from itertools import product

from moderation_lab.config import ExperimentConfig
from moderation_lab.training.runner import run_training


def set_nested_value(config: ExperimentConfig, path: str, value: object) -> None:
    target: object = config
    parts = path.split(".")
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)


def run_sweep(config: ExperimentConfig) -> list[object]:
    keys = list(config.sweep)
    values = [config.sweep[key] for key in keys]
    if not keys:
        return [run_training(config)]
    results = []
    for index, combination in enumerate(product(*values), start=1):
        candidate = deepcopy(config)
        candidate.run.name = f"{config.run.name}-trial-{index}"
        for key, value in zip(keys, combination, strict=True):
            set_nested_value(candidate, key, value)
        results.append(run_training(candidate))
    return results