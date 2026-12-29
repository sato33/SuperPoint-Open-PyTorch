"""Explicit FP32 backend identity for formal Stage 2 inference artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


class Stage2BackendError(ValueError):
    """A requested or recorded Stage 2 inference backend is invalid."""


def configure_stage2_backend(device: str) -> tuple[torch.device, dict[str, Any]]:
    """Resolve an explicit Stage 2 device and disable reduced precision.

    CUDA requests fail closed. There is deliberately no CPU fallback.
    """
    if device == "cpu":
        resolved = torch.device("cpu")
        backend = "cpu"
        execution_scope = "validation"
        cuda_device_name = None
        cuda_capability = None
        cudnn_version = torch.backends.cudnn.version()
        cuda_runtime = torch.version.cuda
    elif device in {"cuda", "cuda:0"}:
        if not torch.cuda.is_available():
            raise Stage2BackendError("Stage 2 CUDA was requested but CUDA is unavailable; CPU fallback is disabled")
        torch.cuda.set_device(0)
        resolved = torch.device("cuda:0")
        backend = "cuda"
        execution_scope = "formal"
        cuda_device_name = torch.cuda.get_device_name(resolved)
        cuda_capability = list(torch.cuda.get_device_capability(resolved))
        cudnn_version = torch.backends.cudnn.version()
        cuda_runtime = torch.version.cuda
    else:
        raise Stage2BackendError("Stage 2 device must be explicitly 'cpu' or 'cuda:0'")

    if torch.is_autocast_enabled(resolved.type):
        raise Stage2BackendError(
            f"Stage 2 {resolved.type.upper()} inference requires autocast to be disabled")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = {
        "schema_version": 1,
        "execution_scope": execution_scope,
        "backend": backend,
        "device": str(resolved),
        "dtype": "float32",
        "autocast": False,
        "memory_format": "channels_last",
        "microbatch": 16,
        "ha_observations": 100,
        "valid_border_margin": 3,
        "torch_version": torch.__version__,
        "torch_git_version": getattr(torch.version, "git_version", None),
        "cuda_runtime_version": cuda_runtime,
        "cudnn_version": cudnn_version,
        "cuda_device_name": cuda_device_name,
        "cuda_device_capability": cuda_capability,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    validate_stage2_backend_identity(identity)
    return resolved, identity


def validate_stage2_backend_identity(value: Any) -> dict[str, Any]:
    """Validate the closed backend identity schema without consulting hardware."""
    keys = {"schema_version", "execution_scope", "backend", "device", "dtype", "autocast", "memory_format",
            "microbatch", "ha_observations", "valid_border_margin", "torch_version",
            "torch_git_version", "cuda_runtime_version", "cudnn_version", "cuda_device_name",
            "cuda_device_capability", "tf32_matmul", "tf32_cudnn"}
    if not isinstance(value, dict) or set(value) != keys:
        raise Stage2BackendError("Stage 2 backend identity fields are incomplete or unexpected")
    backend, device = value.get("backend"), value.get("device")
    if ((backend, device) not in (("cpu", "cpu"), ("cuda", "cuda:0"))
            or value.get("execution_scope") != ("validation" if backend == "cpu" else "formal")
            or value.get("schema_version") != 1 or value.get("dtype") != "float32"
            or value.get("autocast") is not False or value.get("memory_format") != "channels_last"
            or value.get("microbatch") != 16 or value.get("ha_observations") != 100
            or value.get("valid_border_margin") != 3 or value.get("tf32_matmul") is not False
            or value.get("tf32_cudnn") is not False
            or not isinstance(value.get("torch_version"), str) or not value["torch_version"]
            or (value.get("torch_git_version") is not None
                and not isinstance(value.get("torch_git_version"), str))):
        raise Stage2BackendError("Stage 2 backend identity violates the locked FP32 HA100 contract")
    if backend == "cpu":
        if (value.get("cuda_runtime_version") is not None
                and not isinstance(value.get("cuda_runtime_version"), str)):
            raise Stage2BackendError("CPU backend CUDA build version is malformed")
        if (value.get("cudnn_version") is not None
                and type(value.get("cudnn_version")) is not int):
            raise Stage2BackendError("CPU backend cuDNN build version is malformed")
        if value.get("cuda_device_name") is not None or value.get("cuda_device_capability") is not None:
            raise Stage2BackendError("CPU backend identity contains an active CUDA device")
    else:
        capability = value.get("cuda_device_capability")
        if (not isinstance(value.get("cuda_runtime_version"), str)
                or not isinstance(value.get("cudnn_version"), int)
                or not isinstance(value.get("cuda_device_name"), str)
                or not isinstance(capability, list) or len(capability) != 2
                or any(type(part) is not int for part in capability)):
            raise Stage2BackendError("CUDA backend identity lacks runtime, cuDNN, or device details")
    return value
