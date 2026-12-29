"""Border8 MagicPoint training with the Stage 1 checkpoint and draw conventions."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import uuid

import cv2
import numpy as np
import torch

from ..source_compatibility import compatible_source_hashes
from ..storage import atomic_write_json, sha256_file, sha256_value, package_source_hash
from ..teacher_data import configure_device
from ..weights import load_weights, save_weights
from .checkpoint import capture_rng_state, restore_rng_state, save_full_checkpoint, load_full_checkpoint
from .data import DrawSampler, training_loader
from .engine import state_hash, _optimizer, _validate_optimizer, _finite_state, _draw_position
from .losses import full_hard_ce_65
from .stage2_data import TeacherDataset

def stage2_source_hash():
    return package_source_hash(("cli_progress.py", "training/stage2.py", "training/stage2_data.py", "training/stage2_recipe.py",
                                "training/data.py", "training/losses.py", "training/checkpoint.py",
                                "training/engine.py", "augmentation.py", "geometry.py", "model.py", "coco.py"))


def _check_parent(manifest, initial_hash, legacy_parent, formal):
    if not formal:
        return
    expected = manifest.get("parent_state_sha256")
    if expected is not None:
        if not manifest.get("formal_parent_checkpoint_sha256"):
            raise ValueError("formal teacher lacks a verified Stage 1 terminal checkpoint")
        if expected != initial_hash:
            raise ValueError("initial weights differ from the teacher parent")
        return
    if not formal and legacy_parent is None:
        return
    reference = manifest.get("parent_checkpoint", {}).get("sha256")
    if legacy_parent is None or not reference or sha256_file(legacy_parent) != reference:
        raise ValueError("legacy teacher requires its matching --teacher-parent-checkpoint")
    payload = torch.load(legacy_parent, map_location="cpu", weights_only=True)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else None
    if not isinstance(state, dict) or state_hash(state) != initial_hash:
        raise ValueError("legacy teacher parent state differs from initial weights")


def train_stage2(*, data_root, teachers, output, config, device="cpu", cohort="custom",
                 initialize=None, resume=None, stop_after=None, deterministic=False,
                 teacher_parent_checkpoint=None, progress=None):
    if (initialize is None) == (resume is None):
        raise ValueError("specify exactly one of initialize or resume")
    config = copy.deepcopy(config)
    target = configure_device(device, formal=cohort == "formal", deterministic=deterministic)
    cv2.setNumThreads(1)
    data = TeacherDataset(data_root, teachers, seed=config["seed"], cohort=cohort, progress=progress)
    total, batch_size = config["optimizer"]["updates"], config["optimizer"]["batch_size"]
    if stop_after is not None and (type(stop_after) is not int or not 0 < stop_after < total):
        raise ValueError("stop_after must be between zero and target updates")
    formal = (cohort == "formal" and config["profile"] == "formal" and not deterministic
              and (data.manifest.get("cohort") == "formal" or "parent_state_sha256" not in data.manifest))
    if cohort == "formal":
        from ..coco import verify_coco_stage2_dataset
        verify_coco_stage2_dataset(data_root, verify_hashes=True, decode="sample", progress=progress)
        data.verify_all_labels(progress=progress)
        data.verify_image_hash = False
    identity = data.identity
    source_hash = stage2_source_hash()
    payload, start = None, 0
    if resume is not None:
        payload, _ = load_full_checkpoint(resume, expected={
            "stage": "stage2_magicpoint", "model_type": "magicpoint",
            "semantics_version": "stage2_border8_full_hard_ce_no_validation_v1",
            "data_identity": identity, "device": str(target), "cudnn_deterministic": deterministic})
        if payload.get("source_sha256") not in compatible_source_hashes("stage2_training", source_hash):
            raise ValueError("checkpoint training source differs")
        previous = copy.deepcopy(payload["config"])
        current = copy.deepcopy(config)
        previous["model"] = current["model"]
        previous["optimizer"]["updates"] = current["optimizer"]["updates"]
        previous["optimizer"]["total_draws"] = current["optimizer"]["total_draws"]
        previous["profile"] = current["profile"]
        previous["data"]["sampling"]["workers"] = current["data"]["sampling"]["workers"]
        if previous != current or payload["config_sha256"] != sha256_value(payload["config"]):
            raise ValueError("checkpoint configuration differs")
        if payload.get("scheduler_state") is not None:
            raise ValueError("unexpected scheduler state")
        config["model"] = payload["config"]["model"]
        start = payload["update"]
        if type(start) is not int or not 0 <= start < total or (stop_after is not None and stop_after <= start):
            raise ValueError("checkpoint update outside requested range")
        draws = list(DrawSampler(len(data), batch_size, max(0, start - 1), start, config["seed"]))
        pos = _draw_position(start, batch_size, data.identities)
        pos.update(last_optimizer_batch_draw_ids=[d for _, d in draws],
                   last_optimizer_batch_sample_ids=[data.identities[i] for i, _ in draws])
        if pos != payload["draw_position"]:
            raise ValueError("checkpoint draw position differs")
        from ..model import MagicPoint
        with torch.random.fork_rng(devices=[]):
            model = MagicPoint(channels=config["model"]["channels"])
    else:
        model = load_weights(initialize, expected_model_type="magicpoint").float()
        if list(model.channels) != config["model"]["channels"]:
            if cohort == "formal":
                raise ValueError("formal architecture differs from the recipe")
            config["model"]["channels"] = list(model.channels)
            config["profile"] = "custom"
    model = model.to(device=target, dtype=torch.float32, memory_format=torch.channels_last)
    if payload is None:
        initial_hash = state_hash(model.state_dict())
        _check_parent(data.manifest, initial_hash, teacher_parent_checkpoint, cohort == "formal")
    else:
        initial_hash = payload["initial_state_sha256"]
        model.load_state_dict(payload["model_state"], strict=True)
        formal = formal and payload["formal_recipe"]
    optimizer = _optimizer(config, model)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if target.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
        _validate_optimizer(optimizer, model, start, config)
        _finite_state(model, optimizer)
        restore_rng_state(payload["rng_state"], cuda=target.type == "cuda")
    model.train()
    sampling = config["data"]["sampling"]
    end = stop_after if stop_after is not None else total
    loader, loader_rng = training_loader(data, batch_size=batch_size, start_step=start, stop_step=end,
        seed=config["seed"], workers=sampling["workers"], prefetch_factor=2,
        persistent_workers=bool(sampling["workers"]), pin_memory=target.type == "cuda",
        multiprocessing_context="spawn", timeout_seconds=120,
        loader_generator_seed_offset=sampling["loader_generator_seed"])
    out = Path(output).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    resolved = {"schema_version": 1, "config": config, "device": str(target), "cohort": cohort,
                "data_root": str(Path(data_root).absolute()), "teachers": str(Path(teachers).absolute()),
                "data_identity": identity, "source_sha256": source_hash, "formal_recipe": formal,
            "cudnn_deterministic": deterministic,
                "initial_weights_sha256": sha256_file(initialize) if initialize else None,
                "resume_sha256": sha256_file(resume) if resume else None}
    atomic_write_json(out / "resolved_config.json", resolved)
    run_id = payload["run_id"] if payload else uuid.uuid4().hex
    update = start
    window_loss, window_updates = payload["loss_window"] if payload else (0.0, 0)
    last_draws = payload["draw_position"]["last_optimizer_batch_draw_ids"] if payload else []
    last_samples = payload["draw_position"]["last_optimizer_batch_sample_ids"] if payload else []
    summary = {"status": "RUNNING", "formal_recipe": formal, "target_updates": total, "updates": start}

    def save():
        _finite_state(model, optimizer)
        _validate_optimizer(optimizer, model, update, config)
        position = _draw_position(update, batch_size, data.identities)
        position.update(last_optimizer_batch_draw_ids=last_draws, last_optimizer_batch_sample_ids=last_samples)
        checkpoint = {"stage": "stage2_magicpoint", "model_type": "magicpoint",
            "checkpoint_kind": "full_training_checkpoint", "checkpoint_id": f"update-{update:08d}",
            "run_id": run_id, "mode": "formal" if formal else "custom",
            "semantics_version": "stage2_border8_full_hard_ce_no_validation_v1", "update": update,
            "config": config, "config_sha256": sha256_value(config), "device": str(target),
            "data_identity": identity, "source_sha256": source_hash, "formal_recipe": formal,
            "cudnn_deterministic": deterministic,
            "initial_state_sha256": initial_hash,
            "model_state": {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "scheduler_state": None,
            "rng_state": capture_rng_state(cuda=target.type == "cuda"),
            "data_loader_generator_state": loader_rng.get_state(), "draw_position": position,
            "validation_loss": None, "loss_window": [window_loss, window_updates]}
        path = out / f"update-{update:08d}.pt"
        save_full_checkpoint(path, checkpoint)
        summary.update(checkpoint=path.name, updates=update)
        atomic_write_json(out / "run.json", summary)

    if payload is None:
        if progress is not None:
            progress.note("Saving initial training checkpoint")
        save()
    task = None
    if progress is not None:
        progress.note(f"Stage 2 MagicPoint training from update {start:,} to {end:,}")
        task = progress.task("Stage 2 MagicPoint training", end, unit="updates")
        task.resume_at(start)
    checkpoints = set(config["runtime"]["checkpoint_updates"]) | {total}
    try:
        with (out / "training.jsonl").open("x") as log, (out / "draws.jsonl").open("x") as draw_log:
            iterator = iter(loader)
            if payload is not None and start > 0:
                loader_rng.set_state(payload["data_loader_generator_state"])
            for batch in iterator:
                observed = batch["draw"].to(torch.int64).cpu()
                cursor = update * batch_size
                if not torch.equal(observed, torch.arange(cursor, cursor + batch_size)):
                    raise ValueError("unexpected logical draw order")
                image = batch["image"].to(target, non_blocking=True).contiguous(memory_format=torch.channels_last)
                labels = batch["keypoint_map"].to(target, non_blocking=True)
                mask = batch["valid_mask"].to(target, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(image)["logits"]
                loss = full_hard_ce_65(logits, labels, mask)
                if not bool(torch.isfinite(logits).all() & torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite detector output or loss")
                loss.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                    raise FloatingPointError("nonfinite detector gradient")
                optimizer.step()
                update += 1
                if task is not None:
                    task.update(update)
                last_draws, last_samples = observed.tolist(), list(batch["sample_id"])
                draw_log.write(json.dumps({"update": update, "draw_ids": last_draws, "sample_ids": last_samples}) + "\n")
                window_loss += float(loss.detach())
                window_updates += 1
                if update % config["runtime"]["log_interval_updates"] == 0 or update == total:
                    log.write(json.dumps({"update": update, "mean_training_loss": window_loss / window_updates}) + "\n")
                    log.flush()
                    window_loss, window_updates = 0.0, 0
                if update in checkpoints or update == stop_after:
                    draw_log.flush()
                    if progress is not None:
                        progress.note(f"Saving checkpoint at update {update:,}")
                    save()
        if update != end:
            raise RuntimeError("training ended before the requested update")
        if progress is not None:
            progress.note(f"Saving training results at update {update:,} | Output: {out}")
        if update == total:
            save_weights(model, out / "magicpoint.pth")
        summary.update(status="PAUSED" if update != total else "COMPLETED", updates=update,
                       draw_cursor=update * batch_size, validation_performed=False)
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
