"""Restore CLI defaults from a trusted full checkpoint and its run metadata."""
import copy
import json
from pathlib import Path

from ..storage import sha256_value
from .checkpoint import load_full_checkpoint


def resume_options(path):
    checkpoint, _ = load_full_checkpoint(path, expected={})
    stage = {"stage1_magicpoint": 1, "stage2_magicpoint": 2}.get(checkpoint.get("stage"))
    if stage is None or checkpoint.get("config_sha256") != sha256_value(checkpoint.get("config")):
        raise ValueError("unsupported checkpoint or invalid configuration digest")
    checkpoint = dict(checkpoint, cli_stage=stage)
    path = Path(path).expanduser().resolve()
    metadata = path.parent / "resolved_config.json"
    if not metadata.is_file() and path.parent.name == "checkpoints":
        metadata = path.parent.parent / "resolved_config.json"
    run = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
    return checkpoint, run


def resume_config(checkpoint, *, seed=None, learning_rate=None, batch_size=None, updates=None, workers=None):
    config = copy.deepcopy(checkpoint["config"])
    opt = config["optimizer"]
    for key, value in (("learning_rate", learning_rate), ("batch_size", batch_size)):
        if value is not None and value != opt[key]:
            raise ValueError(f"cannot change {key} when resuming")
    if seed is not None and seed != config["seed"]:
        raise ValueError("cannot change seed when resuming")
    if workers is not None:
        sampling = config["data"]["sampling"]
        if checkpoint["cli_stage"] == 2:
            if type(workers) is not int or workers < 0:
                raise ValueError("workers must be a nonnegative integer")
            sampling["workers"] = workers
        elif workers != sampling["workers"]:
            raise ValueError("cannot change workers when resuming")
    if updates is not None:
        if type(updates) is not int or updates < opt["updates"]:
            raise ValueError("resume updates may only extend the original target")
        if updates != opt["updates"]:
            opt["updates"] = updates
            if checkpoint["cli_stage"] == 2:
                opt["total_draws"] = updates * opt["batch_size"]
            config["profile"] = "custom"
    return config
