"""Strict Stage 1 recipe loading and formal-profile guards."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import yaml

from ..storage import sha256_value


class RecipeError(ValueError):
    pass


class _UniqueLoader(yaml.SafeLoader):
    pass


def _unique_map(loader, node, deep=False):
    value = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in value:
            raise RecipeError(f"duplicate YAML key: {key!r}")
        value[key] = loader.construct_object(value_node, deep=deep)
    return value


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_map)


def _mapping(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise RecipeError(f"{label} fields must be exactly {sorted(keys)}")
    return value


def _load_yaml(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
        value = yaml.load(raw.decode("utf-8"), Loader=_UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError, RecipeError) as error:
        raise RecipeError(f"cannot read recipe {path}: {error}") from error
    return value, hashlib.sha256(raw).hexdigest()


def load_stage1_recipe(path: str | Path | None = None) -> dict[str, Any]:
    recipe_path = (Path(path).expanduser() if path is not None else
                   Path(__file__).resolve().parents[1] / "recipes" / "magicpoint_shapes_half_pixel.yaml")
    values, file_sha = _load_yaml(recipe_path)
    validate_stage1_recipe(values)
    return {"values": values, "path": str(recipe_path), "file_sha256": file_sha,
            "resolved_sha256": sha256_value(values)}


def validate_stage1_recipe(value: Any) -> None:
    top_keys = {"schema_version", "recipe_id", "stage", "profile", "seed", "device", "precision",
                "model", "initialization", "data", "loss", "optimizer", "runtime", "adoption"}
    _mapping(value, top_keys, "Stage 1 recipe")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise RecipeError("unsupported Stage 1 recipe schema_version")
    if value["recipe_id"] != "magicpoint_shapes_half_pixel_stage1_v1" or value["stage"] != "stage1_magicpoint":
        raise RecipeError("unsupported Stage 1 recipe identity")
    if value["profile"] not in {"formal", "custom"}:
        raise RecipeError("profile must be formal or custom")
    if type(value["seed"]) is not int or not 0 <= value["seed"] < 2**32:
        raise RecipeError("seed must be an integer in [0, 2**32)")
    if value["device"] != "cpu_or_cuda_explicit" or value["precision"] != "fp32":
        raise RecipeError("device must be explicit and Stage 1 precision must be FP32")

    model = _mapping(value["model"], {"type", "channels", "descriptors"}, "model")
    if model["type"] != "magicpoint" or model["channels"] != [64, 64, 128, 128, 256] or model["descriptors"] is not False:
        raise RecipeError("Stage 1 uses the detector-only MagicPoint model")
    init = _mapping(value["initialization"], {"kind", "weight", "bias", "rng_reset_after_model_construction"}, "initialization")
    if init != {"kind": "scratch", "weight": "xavier_uniform", "bias": "zeros",
                "rng_reset_after_model_construction": True}:
        raise RecipeError("Stage 1 must construct a fresh Xavier/zero-bias model then reset its RNG")

    data = _mapping(value["data"], {"dataset_id", "root", "gt_resize_convention", "train_split",
        "validation_split", "test_split", "expected_counts", "validation_images", "full_supervision",
        "border_exclusion_px", "sampling", "augmentation"}, "data")
    if data["dataset_id"] != "synthetic_shapes_half_pixel_v1" or not isinstance(data["root"], str) or not data["root"]:
        raise RecipeError("Stage 1 requires a dataset identity and a nonempty root path")
    if data["gt_resize_convention"] != "half_pixel" or (data["train_split"], data["validation_split"], data["test_split"]) != ("training", "validation", "test"):
        raise RecipeError("Stage 1 dataset split or half-pixel convention mismatch")
    if data["expected_counts"] != {"training": 66000, "validation": 1320, "test": 3300}:
        raise RecipeError("Stage 1 formal split counts must be 66,000/1,320/3,300")
    if type(data["validation_images"]) is not int or not 1 <= data["validation_images"] <= 1320:
        raise RecipeError("validation_images must be between 1 and 1,320")
    if data["full_supervision"] is not True or type(data["border_exclusion_px"]) is not int or data["border_exclusion_px"] != 0:
        raise RecipeError("invalid full_supervision or border_exclusion_px type")

    sampling = _mapping(data["sampling"], {"kind", "seed_sequence", "sample_rng", "loader_generator_seed_offset",
        "workers", "prefetch_factor", "persistent_workers", "multiprocessing_context", "pin_memory", "timeout_seconds"}, "data.sampling")
    if sampling["kind"] != "epoch_permutation_logical_draw_v1" or sampling["seed_sequence"] != ["seed", "epoch"] or sampling["sample_rng"] != "SeedSequence_seed_draw_split_v1":
        raise RecipeError("unsupported Stage 1 deterministic sampling contract")
    for key in ("loader_generator_seed_offset", "workers", "prefetch_factor", "timeout_seconds"):
        if type(sampling[key]) is not int or sampling[key] < 0:
            raise RecipeError(f"data.sampling.{key} must be a nonnegative integer")
    for key in ("persistent_workers", "pin_memory"):
        if type(sampling[key]) is not bool:
            raise RecipeError(f"data.sampling.{key} must be boolean")
    if sampling["workers"] and (sampling["prefetch_factor"] == 0 or sampling["multiprocessing_context"] != "spawn"):
        raise RecipeError("worker processes require spawn and a positive prefetch factor")
    if sampling["multiprocessing_context"] not in {"spawn", "none"}:
        raise RecipeError("unsupported DataLoader multiprocessing context")

    augmentation = _mapping(data["augmentation"], {"order", "photometric", "homography"}, "data.augmentation")
    if augmentation["order"] != "photometric_then_homography":
        raise RecipeError("Stage 1 augmentation order is fixed to photometric then homography")
    photo = augmentation["photometric"]
    photo = _mapping(photo, {"enable", "random_order", "primitives", "params"}, "data.augmentation.photometric")
    expected_primitives = ["random_brightness", "random_contrast", "additive_speckle_noise",
                           "additive_gaussian_noise", "additive_shade", "motion_blur"]
    if photo["enable"] is not True or photo["random_order"] is not True or photo["primitives"] != expected_primitives:
        raise RecipeError("photometric primitive order/source set mismatch")
    photo_params = photo["params"]
    _mapping(photo_params, set(expected_primitives), "data.augmentation.photometric.params")
    expected_photo = {
        "random_brightness": {"max_abs_change": 75},
        "random_contrast": {"strength_range": [0.3, 1.8]},
        "additive_speckle_noise": {"prob_range": [0.0, 0.0035]},
        "additive_gaussian_noise": {"stddev_range": [0, 15]},
        "additive_shade": {"transparency_range": [-0.5, 0.8], "kernel_size_range": [50, 100], "nb_ellipses": 20},
        "motion_blur": {"max_kernel_size": 7},
    }
    if photo_params != expected_photo:
        raise RecipeError("photometric settings differ from the frozen Stage 1 source")
    homography = _mapping(augmentation["homography"], {"enabled", "patch_ratio", "perspective_amplitude_x",
        "perspective_amplitude_y", "scaling_amplitude", "max_angle", "allow_artifacts",
        "translation_overflow", "valid_border_margin"}, "data.augmentation.homography")
    if homography != {"enabled": True, "patch_ratio": 0.8, "perspective_amplitude_x": 0.2,
                      "perspective_amplitude_y": 0.2, "scaling_amplitude": 0.2,
                      "max_angle": 1.57, "allow_artifacts": True,
                      "translation_overflow": 0.05, "valid_border_margin": 2}:
        raise RecipeError("homography settings differ from the frozen Stage 1 source")

    loss = _mapping(value["loss"], {"kind", "stride", "classes", "foreground_classes", "dustbin_class",
        "supervise_all_cells", "empty_cells", "collision_target", "score_weighting", "border8"}, "loss")
    if loss != {"kind": "full_hard_ce_65_v1", "stride": 8, "classes": 65,
               "foreground_classes": 64, "dustbin_class": 64, "supervise_all_cells": True,
               "empty_cells": "dustbin",
               "collision_target": "2 * target + dustbin + 0.1 * rand_like; argmax(dim=1)",
               "score_weighting": False, "border8": False}:
        raise RecipeError("Stage 1 loss must be full 65-way Hard CE with no weighting or Border8")

    optimizer = _mapping(value["optimizer"], {"type", "learning_rate", "betas", "eps", "weight_decay",
        "amsgrad", "updates", "batch_size", "scheduler", "descriptor_loss"}, "optimizer")
    if optimizer["type"] != "Adam" or optimizer["scheduler"] != "none" or optimizer["descriptor_loss"] is not False:
        raise RecipeError("Stage 1 uses fresh Adam, no scheduler, and no descriptor loss")
    if (type(optimizer["learning_rate"]) not in (int, float)
            or not math.isfinite(optimizer["learning_rate"]) or optimizer["learning_rate"] <= 0):
        raise RecipeError("learning_rate must be positive")
    if optimizer["betas"] != [0.9, 0.999] or optimizer["eps"] != 1.0e-8 or optimizer["weight_decay"] != 0.0 or optimizer["amsgrad"] is not False:
        raise RecipeError("Stage 1 Adam settings differ from the frozen implementation")
    for key in ("updates", "batch_size"):
        if type(optimizer[key]) is not int or optimizer[key] < 1:
            raise RecipeError(f"optimizer.{key} must be a positive integer")

    runtime = _mapping(value["runtime"], {"model_device", "cuda_tf32", "cudnn_tf32", "validation_batch_size",
        "validation_interval_updates", "log_interval_updates", "checkpoint_interval_updates",
        "early_checkpoint_updates", "checkpoint_schema_version"}, "runtime")
    if runtime["model_device"] != "explicit" or runtime["cuda_tf32"] is not False or runtime["cudnn_tf32"] is not False:
        raise RecipeError("Stage 1 requires explicit device and disabled TF32")
    for key in ("validation_batch_size", "validation_interval_updates", "log_interval_updates",
                "checkpoint_interval_updates", "checkpoint_schema_version"):
        if type(runtime[key]) is not int or runtime[key] < 1:
            raise RecipeError(f"runtime.{key} must be a positive integer")
    if runtime["checkpoint_schema_version"] != 1:
        raise RecipeError("unsupported full checkpoint schema_version")
    if runtime["early_checkpoint_updates"] != [0, 100, 300, 1000]:
        raise RecipeError("early checkpoint milestones differ from the frozen Stage 1 recipe")
    adoption = _mapping(value["adoption"], {"rule", "require_formal_run", "require_completed_manifest",
        "require_update_count", "require_checkpoint_kind", "prohibit_monitor_best_and_latest_discovery"}, "adoption")
    if adoption != {"rule": "terminal_50000_only", "require_formal_run": True,
                    "require_completed_manifest": True, "require_update_count": 50000,
                    "require_checkpoint_kind": "full_training_checkpoint",
                    "prohibit_monitor_best_and_latest_discovery": True}:
        raise RecipeError("Stage 1 terminal adoption contract mismatch")

    if value["profile"] == "formal":
        if (value["seed"] != 0 or not data["full_supervision"] or data["border_exclusion_px"] != 0
                or data["validation_images"] != 64 or optimizer["learning_rate"] != 0.001
                or optimizer["updates"] != 50000 or optimizer["batch_size"] != 64
                or sampling["loader_generator_seed_offset"] != 821
                or sampling["workers"] != 10 or sampling["prefetch_factor"] != 2
                or sampling["persistent_workers"] is not True
                or sampling["multiprocessing_context"] != "spawn"
                or sampling["pin_memory"] is not True or sampling["timeout_seconds"] != 120
                or runtime["validation_batch_size"] != 50
                or runtime["validation_interval_updates"] != 5000
                or runtime["checkpoint_interval_updates"] != 5000
                or runtime["log_interval_updates"] != 100):
            raise RecipeError("formal profile contains a custom Stage 1 value")
