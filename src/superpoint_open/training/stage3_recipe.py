"""Resolve the frozen Stage 3 recipe and explicit general-use controls."""
import copy
from pathlib import Path

from .recipes import _load_yaml


def resolve_stage3_recipe(path=None, *, seed=None, learning_rate=None, batch_size=None,
                          updates=None, workers=None):
    bundled = Path(__file__).resolve().parents[1] / "recipes/superpoint_coco_stage3.yaml"
    formal, _ = _load_yaml(bundled)
    config, _ = _load_yaml(Path(path).expanduser()) if path else (copy.deepcopy(formal), None)
    if config != formal:
        raise ValueError("use the frozen Stage 3 recipe and CLI overrides for custom runs")
    config = copy.deepcopy(config)
    for value, name in ((seed, "seed"), (batch_size, "batch_size"), (updates, "updates"),
                        (workers, "workers")):
        if value is not None and (type(value) is not int or value < (0 if name in ("seed", "workers") else 1)):
            raise ValueError(f"invalid {name}")
    if learning_rate is not None and not 0 < learning_rate < float("inf"):
        raise ValueError("learning rate must be finite and positive")
    opt = config["optimizer"]
    sampling = config["data"]["sampling"]
    if seed is not None:
        config["seed"] = seed
    if learning_rate is not None:
        opt["learning_rate"] = learning_rate
        opt["minimum_learning_rate"] = learning_rate * 0.1
    if batch_size is not None:
        opt["batch_size"] = batch_size
        sampling["batch_size_pairs"] = batch_size
    if updates is not None:
        opt["target_updates"] = updates
        if updates != formal["optimizer"]["target_updates"]:
            opt["flat_updates"] = max(1, int(updates * 0.7))
        opt["total_pair_draws"] = opt["target_updates"] * opt["batch_size"]
    if batch_size is not None or updates is not None:
        sampling["total_pair_draws"] = opt["total_pair_draws"]
        sampling["total_views"] = 2 * opt["total_pair_draws"]
    if workers is not None:
        sampling["workers"] = workers
        if not workers:
            sampling["pin_memory"] = False
    if config != formal:
        config["profile"] = "custom"
    return config
