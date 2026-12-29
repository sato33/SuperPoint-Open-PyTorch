"""Stage 1 training with explicit, portable checkpoints and logical draw sampling."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from ..cli_progress import progress_iter
from ..model import MagicPoint
from ..storage import atomic_write_json, sha256_file, sha256_value
from ..weights import load_weights, save_weights
from ..shapes import verify_shapes_manifest
from .checkpoint import (capture_rng_state, restore_rng_state, save_full_checkpoint,
                         load_full_checkpoint)
from .data import DrawSampler, ShapesDataset, training_loader, validation_loader
from .losses import full_hard_ce_65
from .recipes import load_stage1_recipe, validate_stage1_recipe


def make_scratch_model(seed, channels):
    # Model construction must leave the training RNG at its separately seeded position.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return MagicPoint(channels=channels)


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def resolve_recipe(path=None, *, seed=None, learning_rate=None, batch_size=None, updates=None, workers=None):
    bundle = load_stage1_recipe(path)
    config = copy.deepcopy(bundle["values"])
    for key, value in (("learning_rate", learning_rate), ("batch_size", batch_size), ("updates", updates)):
        if value is not None:
            config["optimizer"][key] = value
    if seed is not None:
        config["seed"] = seed
    if workers is not None:
        sampling = config["data"]["sampling"]
        sampling["workers"] = workers
        if workers == 0:
            sampling.update(persistent_workers=False, multiprocessing_context="none", pin_memory=False,
                            timeout_seconds=0)
        elif sampling["multiprocessing_context"] == "none":
            sampling.update(multiprocessing_context="spawn", persistent_workers=True)

    formal = load_stage1_recipe()["values"]
    # A path change alone does not alter the computation.
    scientific = copy.deepcopy(config)
    scientific["data"]["root"] = formal["data"]["root"]
    scientific["profile"] = formal["profile"]
    if scientific != formal or bundle["values"]["profile"] != "formal":
        config["profile"] = "custom"
    validate_stage1_recipe(config)
    return config


def _initialize_weights(model, path):
    # Validate the standard state dictionary first, then let PyTorch convert
    # compatible floating weights to the FP32 training model.
    source = load_weights(path, expected_model_type="magicpoint")
    if source.channels != model.channels:
        raise ValueError("Initial MagicPoint architecture differs from the recipe")
    model.load_state_dict(source.state_dict(), strict=True)


def _optimizer(config, model):
    spec = config["optimizer"]
    return torch.optim.Adam(model.parameters(), lr=spec["learning_rate"],
                            betas=tuple(spec["betas"]), eps=spec["eps"],
                            weight_decay=spec["weight_decay"], amsgrad=spec["amsgrad"])


def _validation_loss(model, loader, device, progress=None):
    previous_mode = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        with torch.inference_mode():
            for batch in progress_iter(loader, progress, "Validating Stage 1 batches", len(loader) if progress is not None else None):
                image = batch["image"].to(device)
                loss = full_hard_ce_65(model(image)["logits"],
                                       batch["keypoint_map"].to(device), batch["valid_mask"].to(device))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite validation loss")
                total += float(loss) * len(image)
                count += len(image)
    finally:
        model.train(previous_mode)
    if not count:
        raise ValueError("Empty validation loader")
    return total / count


def _validate_optimizer(optimizer, model, update, config):
    spec = config["optimizer"]
    if set(optimizer.state) != (set(model.parameters()) if update else set()):
        raise ValueError("Checkpoint Adam state is incomplete")
    for parameter, state in optimizer.state.items():
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Checkpoint Adam state fields differ")
        if not isinstance(state["step"], torch.Tensor) or state["step"].ndim != 0 or state["step"].item() != update:
            raise ValueError("Checkpoint optimizer step differs")
        for key in ("exp_avg", "exp_avg_sq"):
            if state[key].shape != parameter.shape or state[key].dtype != parameter.dtype:
                raise ValueError("Checkpoint Adam momentum shape or dtype differs")
    for group in optimizer.param_groups:
        if (group["lr"] != spec["learning_rate"] or tuple(group["betas"]) != tuple(spec["betas"])
                or group["eps"] != spec["eps"] or group["weight_decay"] != spec["weight_decay"]
                or any(group.get(key) for key in ("amsgrad", "maximize", "capturable", "differentiable",
                                                   "foreach", "fused", "decoupled_weight_decay"))):
            raise ValueError("Checkpoint Adam settings differ")


def _finite_state(model, optimizer):
    if any(not bool(torch.isfinite(t).all()) for t in model.state_dict().values()):
        raise FloatingPointError("Nonfinite model state")
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise FloatingPointError("Nonfinite optimizer state")


def _draw_position(update, batch_size, identities):
    cursor = update * batch_size
    return {"logical_draw_cursor": cursor, "next_draw": cursor,
            "last_consumed_draw": cursor - 1,
            "sampler_epoch": cursor // len(identities), "sampler_offset": cursor % len(identities),
            "worker_prefetch_is_not_consumption": True,
            "worker_rng_policy": "all_aug_rng_is_per_logical_draw_seed_sequence_v1"}


def train_magicpoint(*, data_root, output, config=None, device="cpu", initialize=None,
                     resume=None, stop_after=None, deterministic=False, progress=None):
    """Train or resume into a new output directory. stop_after saves a resumable partial run."""
    config = copy.deepcopy(config if config is not None else resolve_recipe())
    validate_stage1_recipe(config)
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a bool")
    if initialize is not None and resume is not None:
        raise ValueError("Choose either initial weights or a training checkpoint")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Device must be CPU or CUDA")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if target.type == "cuda":
        target = torch.device("cuda", target.index if target.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(target)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = deterministic
    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    root = Path(data_root).expanduser().absolute()
    manifest = verify_shapes_manifest(root, progress=progress)
    data_config = config["data"]
    common = dict(seed=config["seed"], expected_convention=data_config["gt_resize_convention"],
                  augmentation=data_config["augmentation"], full_supervision=data_config["full_supervision"],
                  expected_dataset_id=data_config["dataset_id"], manifest=manifest)
    train_data = ShapesDataset(root, data_config["train_split"], **common)
    valid_data = ShapesDataset(root, data_config["validation_split"],
                               validation_size=min(data_config["validation_images"], manifest["counts"]["validation"]),
                               **common)
    identity = {"dataset_id": manifest["dataset_id"], "manifest_sha256": sha256_file(root / "manifest.json"),
                "split_sha256": manifest["split_sha256"], "counts": manifest["counts"],
                "validation_samples": len(valid_data)}
    total = config["optimizer"]["updates"]
    if stop_after is not None and (type(stop_after) is not int or not 0 < stop_after < total):
        raise ValueError("stop_after must be between zero and the target update")
    batch_size = config["optimizer"]["batch_size"]
    payload = None
    start = 0
    if resume is not None:
        payload, _ = load_full_checkpoint(resume, expected={
            "stage": "stage1_magicpoint", "model_type": "magicpoint", "data_identity": identity,
            "device": str(target), "cudnn_deterministic": deterministic,
            "semantics_version": "stage1_full_hard_ce_v1"})
        if payload.get("scheduler_state") is not None or payload.get("config_sha256") != sha256_value(payload["config"]):
            raise ValueError("Checkpoint scheduler or configuration identity differs")
        previous = copy.deepcopy(payload["config"])
        current = copy.deepcopy(config)
        # Extending the requested update count is safe. Other changes require fresh weights.
        previous["optimizer"]["updates"] = current["optimizer"]["updates"]
        previous["profile"] = current["profile"]
        previous["data"]["root"] = current["data"]["root"]
        if previous != current:
            raise ValueError("Checkpoint training configuration differs")
        start = payload["update"]
        if type(start) is not int or not 0 <= start < total or (stop_after is not None and stop_after <= start):
            raise ValueError("Checkpoint update is outside the requested training range")
        position = _draw_position(start, batch_size, train_data.identities)
        draws = list(DrawSampler(len(train_data), batch_size, max(0, start - 1), start, config["seed"]))
        position.update(last_optimizer_batch_draw_ids=[d for _, d in draws],
                        last_optimizer_batch_sample_ids=[train_data.identities[i] for i, _ in draws])
        if payload["draw_position"] != position:
            raise ValueError("Checkpoint logical draw position differs")

    out = Path(output).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    model = make_scratch_model(config["seed"], config["model"]["channels"]).to(target)
    if initialize is not None:
        _initialize_weights(model, initialize)
    initial_hash = state_hash(model.state_dict())
    optimizer = _optimizer(config, model)
    model.train()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if target.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    if payload is not None:
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        _validate_optimizer(optimizer, model, start, config)
        _finite_state(model, optimizer)
        restore_rng_state(payload["rng_state"], cuda=target.type == "cuda")
        initial_hash = payload["initial_state_sha256"]

    sampling = data_config["sampling"]
    loader, loader_rng = training_loader(
        train_data, batch_size=batch_size, start_step=start, stop_step=total, seed=config["seed"],
        workers=sampling["workers"], prefetch_factor=sampling["prefetch_factor"],
        persistent_workers=sampling["persistent_workers"], pin_memory=sampling["pin_memory"] and target.type == "cuda",
        multiprocessing_context=sampling["multiprocessing_context"], timeout_seconds=sampling["timeout_seconds"],
        loader_generator_seed_offset=sampling["loader_generator_seed_offset"])
    valid_loader = validation_loader(valid_data, batch_size=config["runtime"]["validation_batch_size"])
    runtime = config["runtime"]
    checkpoints = set(runtime["early_checkpoint_updates"])
    checkpoints.update(range(runtime["checkpoint_interval_updates"], total + 1, runtime["checkpoint_interval_updates"]))
    validation_updates = checkpoints | set(range(runtime["validation_interval_updates"], total + 1,
                                                 runtime["validation_interval_updates"])) | {total}
    update = start
    last_draws, last_samples = [], []
    window_loss, window_updates = 0.0, 0
    if payload is None:
        last_validation = _validation_loss(model, valid_loader, target, progress=progress)
    else:
        last_validation = payload["validation_loss"]
        window_loss, window_updates = payload["loss_window"]
        last_draws = payload["draw_position"]["last_optimizer_batch_draw_ids"]
        last_samples = payload["draw_position"]["last_optimizer_batch_sample_ids"]

    formal = config["profile"] == "formal" and target.type == "cuda" and manifest["generation_mode"] == "formal" and initialize is None and not deterministic
    # Resume retains the original initialization identity and profile.
    if payload is not None:
        formal = formal and payload["formal_recipe"]
    if formal and initial_hash != "cf8987d2e44714dd713bcb4b405d0fee78da8afc4c1fcf3cb7a3b44bc58e458b":
        raise ValueError("Formal MagicPoint initialization differs from the Stage 1 reference")
    resolved = {"schema_version": 1, "config": config, "device": str(target), "data_root": str(root),
                "data_identity": identity, "formal_recipe": formal, "cudnn_deterministic": deterministic,
                "initial_weights_sha256": sha256_file(initialize) if initialize is not None else None,
                "resume_sha256": sha256_file(resume) if resume is not None else None}
    atomic_write_json(out / "resolved_config.json", resolved)
    summary = {"status": "RUNNING", "formal_recipe": formal, "config_sha256": sha256_value(config),
               "initial_state_sha256": initial_hash, "target_updates": total, "updates": start}
    atomic_write_json(out / "run.json", summary)

    def save():
        _finite_state(model, optimizer)
        _validate_optimizer(optimizer, model, update, config)
        position = _draw_position(update, batch_size, train_data.identities)
        position.update(last_optimizer_batch_draw_ids=last_draws,
                        last_optimizer_batch_sample_ids=last_samples)
        checkpoint = {"stage": "stage1_magicpoint", "model_type": "magicpoint",
                      "semantics_version": "stage1_full_hard_ce_v1", "update": update,
                      "config": config, "config_sha256": sha256_value(config), "device": str(target), "data_identity": identity,
                      "formal_recipe": formal, "cudnn_deterministic": deterministic, "initial_state_sha256": initial_hash,
                      "model_state": {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": None,
                      "rng_state": capture_rng_state(cuda=target.type == "cuda"),
                      "data_loader_generator_state": loader_rng.get_state(),
                      "draw_position": position, "validation_loss": last_validation,
                      "loss_window": [window_loss, window_updates]}
        path = out / f"update-{update:08d}.pt"
        save_full_checkpoint(path, checkpoint)
        summary["checkpoint"] = path.name
        summary["updates"] = update
        atomic_write_json(out / "run.json", summary)

    if payload is None:
        if progress is not None:
            progress.note("Saving initial training checkpoint")
        save()
    task = None
    if progress is not None:
        end = stop_after if stop_after is not None else total
        progress.note(f"Stage 1 MagicPoint training from update {start:,} to {end:,}")
        task = progress.task("Stage 1 MagicPoint training", end, unit="updates")
        task.resume_at(start)
    try:
        with (out / "training.jsonl").open("x", encoding="utf-8") as log, \
             (out / "draws.jsonl").open("x", encoding="utf-8") as draws_log:
            iterator = iter(loader)
            if payload is not None and start > 0:
                # Worker augmentation depends only on logical draws. Preserve the
                # saved loader generator position across the new iterator.
                loader_rng.set_state(payload["data_loader_generator_state"])
            for batch in iterator:
                cursor = update * batch_size
                observed = batch["draw"].to(torch.int64).cpu()
                if not torch.equal(observed, torch.arange(cursor, cursor + batch_size)):
                    raise ValueError("Unexpected logical draw order")
                image = batch["image"].to(target, non_blocking=True)
                labels = batch["keypoint_map"].to(target, non_blocking=True)
                mask = batch["valid_mask"].to(target, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(image)["logits"]
                loss = full_hard_ce_65(logits, labels, mask)
                if not bool(torch.isfinite(logits).all() & torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite detector output or loss")
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                    raise FloatingPointError("Nonfinite detector gradient")
                optimizer.step()
                update += 1
                if task is not None:
                    task.update(update)
                last_draws, last_samples = observed.tolist(), list(batch["sample_id"])
                draws_log.write(json.dumps({"update": update, "draw_ids": last_draws, "sample_ids": last_samples}) + "\n")
                window_loss += float(loss.detach())
                window_updates += 1
                if update % runtime["log_interval_updates"] == 0 or update == total:
                    log.write(json.dumps({"update": update, "mean_training_loss": window_loss / window_updates}) + "\n")
                    log.flush()
                    window_loss, window_updates = 0.0, 0
                if update in validation_updates:
                    if progress is not None:
                        progress.note(f"Validating Stage 1 at update {update:,}")
                    last_validation = _validation_loss(model, valid_loader, target, progress=progress)
                if update in validation_updates or update == stop_after:
                    draws_log.flush()
                    if progress is not None:
                        progress.note(f"Saving checkpoint at update {update:,}")
                    save()
                if update == stop_after or update == total:
                    break
        expected = stop_after if stop_after is not None else total
        if update != expected:
            raise RuntimeError(f"Training ended at {update}, expected {expected}")
        if progress is not None:
            progress.note(f"Saving training results at update {update:,} | Output: {out}")
        if update == total:
            save_weights(model, out / "magicpoint.pth")
        summary.update(status="PAUSED" if update != total else "COMPLETED", updates=update,
                       validation_loss=last_validation, draw_cursor=update * batch_size)
        atomic_write_json(out / "run.json", summary)
        if task is not None:
            task.finish("completed" if update == total else "paused")
        return summary
    except BaseException as error:
        if task is not None:
            task.finish("failed")
        summary.update(status="FAILED", updates=update, error=f"{type(error).__name__}: {error}")
        atomic_write_json(out / "run.json", summary)
        raise
