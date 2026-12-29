"""Save and load standard PyTorch state dictionaries."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import torch
from torch import nn

from .model import MagicPoint, SuperPoint


def save_weights(model: nn.Module, path: str | Path) -> Path:
    """Save a state_dict to a new .pth file."""
    destination = Path(path).expanduser()
    if destination.suffix.lower() != ".pth":
        raise ValueError("weight output must have a .pth extension")
    if os.path.lexists(destination):
        raise FileExistsError(f"weight export already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(model.state_dict(), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
    finally:
        os.unlink(temporary)
    return destination


def _construct_model(state: dict, expected_model_type: str | None) -> SuperPoint:
    """Infer the public architecture from its convolution weights."""
    try:
        first = state["backbone.0.0.0.weight"]
        channels = [state[f"backbone.{i}.0.0.weight"].shape[0] for i in range(4)]
        channels.append(state["detector.0.0.weight"].shape[0])
        if not isinstance(first, torch.Tensor) or first.dtype not in (
            torch.float16, torch.bfloat16, torch.float32, torch.float64
        ):
            raise ValueError("unsupported model parameter dtype")
        kind = "superpoint" if any(k.startswith("descriptor.") for k in state) else "magicpoint"
        if expected_model_type is not None and kind != expected_model_type:
            raise ValueError(f"weight model_type {kind!r} does not match expected {expected_model_type!r}")
        with torch.device("meta"):
            model = (SuperPoint if kind == "superpoint" else MagicPoint)(channels=channels)
        return model.to(dtype=first.dtype)
    except (KeyError, AttributeError, TypeError, IndexError, RuntimeError, OverflowError) as error:
        raise ValueError(f"invalid SuperPoint state_dict: {error}") from error


def _validate_state(state: dict, model: nn.Module) -> None:
    expected = model.state_dict()
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    if missing or unexpected:
        raise ValueError(f"state_dict keys differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for name, reference in expected.items():
        tensor = state[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.is_nested or tensor.device.type != "cpu"):
            raise ValueError(f"state tensor {name!r} must be a dense CPU tensor")
        if tensor.shape != reference.shape:
            raise ValueError(f"state tensor {name!r} has shape {tuple(tensor.shape)}, expected {tuple(reference.shape)}")
        if tensor.dtype != reference.dtype:
            raise ValueError(f"state tensor {name!r} has dtype {tensor.dtype}, expected {reference.dtype}")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"state tensor {name!r} contains NaN or Inf")


def load_weights(path: str | Path, *, device: str | torch.device = "cpu",
                 model: nn.Module | None = None,
                 expected_model_type: str | None = None) -> nn.Module:
    """Load a state_dict strictly. Supply a model for a custom architecture.

    The file contains a standard PyTorch state dictionary.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"weight file not found: {source}")
    if expected_model_type not in (None, "superpoint", "magicpoint"):
        raise ValueError("expected_model_type must be 'superpoint', 'magicpoint', or None")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {target} was requested but CUDA is unavailable")
    try:
        state = torch.load(source, weights_only=True, map_location="cpu")
    except Exception as error:
        raise ValueError(f"could not safely read weight file {source}: {error}") from error
    if (not isinstance(state, dict) or not state
            or any(not isinstance(key, str) for key in state)):
        raise ValueError("state_dict must be a nonempty string-keyed mapping")
    if model is None:
        model = _construct_model(state, expected_model_type)
        _validate_state(state, model)
        model.to_empty(device="cpu")
    else:
        if expected_model_type is not None:
            kind = ("magicpoint" if isinstance(model, MagicPoint) or
                    isinstance(model, SuperPoint) and model.detector_only else
                    "superpoint" if isinstance(model, SuperPoint) else None)
            if kind != expected_model_type:
                raise ValueError("supplied model does not match expected_model_type")
        _validate_state(state, model)
    model.load_state_dict(state, strict=True)
    return model.to(target).eval()
