from pathlib import Path

from moderation_lab.config import load_config


def test_example_config_loads() -> None:
    config = load_config(Path("configs/example-local.yaml"))
    assert config.model.base_model == "distilbert-base-uncased"
    assert config.training.device == "auto"