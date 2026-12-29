"""Load the frozen recipe and apply explicitly recorded general-use overrides."""
import copy
from pathlib import Path

from .recipes import _load_yaml
from .stage2_data import STAGE2_HOMOGRAPHY, STAGE2_PHOTOMETRIC


def resolve_stage2_recipe(path=None, *, seed=None, learning_rate=None, batch_size=None,
                          updates=None, workers=None):
    bundled = Path(__file__).resolve().parents[1] / "recipes" / "magicpoint_coco_border8.yaml"
    formal, _ = _load_yaml(bundled)
    config, _ = _load_yaml(Path(path).expanduser()) if path else (copy.deepcopy(formal), None)
    if not isinstance(config, dict) or set(config) != set(formal):
        raise ValueError("invalid Stage 2 recipe fields")
    # The scientific contract is fixed. General use changes only the supported controls.
    normalized = copy.deepcopy(config)
    normalized["profile"] = formal["profile"]
    normalized["seed"] = formal["seed"]
    normalized["data"]["root"] = formal["data"]["root"]
    normalized["data"]["teacher_root"] = formal["data"]["teacher_root"]
    normalized["data"]["sampling"]["workers"] = formal["data"]["sampling"]["workers"]
    for key in ("learning_rate", "batch_size", "updates", "total_draws"):
        normalized["optimizer"][key] = formal["optimizer"][key]
    if normalized != formal or config["profile"] not in ("formal", "custom"):
        raise ValueError("Stage 2 scientific recipe differs from the supported contract")
    for key, value in (("learning_rate", learning_rate), ("batch_size", batch_size), ("updates", updates)):
        if value is not None:
            config["optimizer"][key] = value
    if seed is not None:
        config["seed"] = seed
    if workers is not None:
        config["data"]["sampling"]["workers"] = workers
    opt = config["optimizer"]
    import math
    if (type(config["seed"]) is not int or config["seed"] < 0 or config["seed"] >= 2**32
            or type(opt["batch_size"]) is not int or opt["batch_size"] < 1
            or type(opt["updates"]) is not int or opt["updates"] < 1
            or type(opt["learning_rate"]) not in (float, int) or not math.isfinite(opt["learning_rate"])
            or opt["learning_rate"] <= 0 or type(config["data"]["sampling"]["workers"]) is not int
            or config["data"]["sampling"]["workers"] < 0):
        raise ValueError("invalid Stage 2 training controls")
    opt["total_draws"] = opt["updates"] * opt["batch_size"]
    check = copy.deepcopy(config)
    check["profile"] = formal["profile"]
    check["data"]["root"] = formal["data"]["root"]
    check["data"]["teacher_root"] = formal["data"]["teacher_root"]
    # DataLoader worker count changes scheduling only; each logical draw carries
    # its own deterministic RNG stream and is checked by the training loop.
    check["data"]["sampling"]["workers"] = formal["data"]["sampling"]["workers"]
    if check != formal:
        config["profile"] = "custom"
    return config
