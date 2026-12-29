"""Trusted full training-checkpoint serialization and exact resume guards.

Full training checkpoints contain optimizer state and Python pickle-compatible
containers. Load them only from trusted training outputs; this loader always
uses ``weights_only=True`` and never falls back to unsafe pickle loading.
"""
from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..storage import sha256_file


FORMAT = "superpoint_open.training_checkpoint"
SCHEMA_VERSION = 1


class CheckpointError(ValueError):
    pass


def capture_rng_state(*, cuda: bool) -> dict[str, Any]:
    name, keys, position, has_gauss, cached_gauss = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": {"bit_generator": name, "keys": keys.tolist(), "position": int(position),
                  "has_gauss": int(has_gauss), "cached_gaussian": float(cached_gauss)},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if cuda else [],
    }
    return result


def restore_rng_state(value: Any, *, cuda: bool) -> None:
    if not isinstance(value, dict) or set(value) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise CheckpointError("checkpoint RNG state fields are invalid")
    try:
        random.setstate(value["python"])
        state = value["numpy"]
        if set(state) != {"bit_generator", "keys", "position", "has_gauss", "cached_gaussian"}:
            raise CheckpointError("checkpoint NumPy RNG state is invalid")
        np.random.set_state((state["bit_generator"], np.asarray(state["keys"], dtype=np.uint32),
                             int(state["position"]), int(state["has_gauss"]),
                             float(state["cached_gaussian"])))
        if type(value["torch_cpu"]) is not torch.Tensor or value["torch_cpu"].dtype != torch.uint8:
            raise CheckpointError("checkpoint Torch CPU RNG state is invalid")
        torch.set_rng_state(value["torch_cpu"])
        if cuda:
            if not torch.cuda.is_available() or not isinstance(value["torch_cuda"], list):
                raise CheckpointError("checkpoint CUDA RNG state cannot be restored")
            if len(value["torch_cuda"]) != torch.cuda.device_count():
                raise CheckpointError("checkpoint CUDA device count differs")
            torch.cuda.set_rng_state_all(value["torch_cuda"])
        elif value["torch_cuda"] != []:
            raise CheckpointError("CPU resume refuses a checkpoint with CUDA RNG state")
    except (TypeError, ValueError, RuntimeError) as error:
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError(f"could not restore checkpoint RNG state: {error}") from error


def save_full_checkpoint(path: str | Path, payload: dict[str, Any]) -> str:
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    value = {"format": FORMAT, "schema_version": SCHEMA_VERSION, **payload}
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Linking is atomic and cannot replace a checkpoint created concurrently.
        os.link(temporary, target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return sha256_file(target)


def load_full_checkpoint(path: str | Path, *, expected: dict[str, Any],
                         expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """Load a trusted training artifact with safe unpickling and exact identity checks."""
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise CheckpointError(f"full training checkpoint must be a regular file: {target}")
    digest = sha256_file(target)
    if expected_sha256 is not None and digest != expected_sha256:
        raise CheckpointError("full training checkpoint SHA256 mismatch")
    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CheckpointError(f"cannot safely load full training checkpoint: {error}") from error
    if not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError("unsupported full training checkpoint format/schema")
    if sha256_file(target) != digest:
        raise CheckpointError("full training checkpoint changed during loading")
    for key, value in expected.items():
        if payload.get(key) != value:
            raise CheckpointError(f"full checkpoint {key} mismatch")
    return payload, digest
