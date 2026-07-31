import pytest

from moderation_lab.training.device import resolve_device


def test_cpu_device_is_always_available() -> None:
    assert resolve_device("cpu").selected == "cpu"


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="device"):
        resolve_device("tpu")