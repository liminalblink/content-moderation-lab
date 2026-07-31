from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DeviceInfo:
    requested: str
    selected: str
    cuda_available: bool
    torch_version: str
    cuda_version: str | None
    gpu_name: str | None
    memory_gib: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_device(requested: str) -> DeviceInfo:
    import torch

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    cuda_available = torch.cuda.is_available()
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
    selected = "cuda" if requested == "cuda" or (requested == "auto" and cuda_available) else "cpu"
    properties = torch.cuda.get_device_properties(0) if cuda_available else None
    return DeviceInfo(
        requested=requested,
        selected=selected,
        cuda_available=cuda_available,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if cuda_available else None,
        memory_gib=round(properties.total_memory / 1024**3, 2) if properties else None,
    )