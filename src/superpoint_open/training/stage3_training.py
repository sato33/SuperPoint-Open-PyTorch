"""SuperPoint Stage 3 training with resumable logical draws."""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import uuid
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from ..model import MagicPoint, SuperPoint
from ..source_compatibility import compatible_source_hashes
from ..storage import atomic_write_json, sha256_file, sha256_value, package_source_hash
from ..teacher_data import configure_device
from ..weights import load_weights, save_weights
from .checkpoint import capture_rng_state, restore_rng_state, save_full_checkpoint, load_full_checkpoint
from .data import DrawSampler, worker_init
from .engine import _draw_position, _finite_state
from .stage3_data import Stage3PairDataset
from .stage3_geometry import stage3_pair_collate
from .stage3_loss import detector_cells_valid, stage3_total_loss
from .stage3_recipe import resolve_stage3_recipe


class Stage3TrainingError(RuntimeError):
    pass

def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()

def initialize_superpoint_from_magicpoint(parent: MagicPoint | dict[str, torch.Tensor], *,
                                           seed: int = 0,
                                           channels: tuple[int, ...] = (64, 64, 128, 128, 256)
                                           ) -> tuple[SuperPoint, str]:
    """Seed the complete constructor, transfer shared MP keys, retain descriptors."""
    if type(seed) is not int or seed < 0:
        raise Stage3TrainingError("constructor seed must be nonnegative")
    state = parent.state_dict() if isinstance(parent, MagicPoint) else parent
    if not isinstance(state, dict):
        raise Stage3TrainingError("Stage 2 parent must be a MagicPoint or tensor state dictionary")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = SuperPoint(channels=channels)
    before = model.state_dict()
    descriptor = {key: value.detach().clone() for key, value in before.items()
                  if key.startswith("descriptor.")}
    shared = {key: value for key, value in state.items()
              if key.startswith(("backbone.", "detector."))}
    expected_shared = {key for key in before if key.startswith(("backbone.", "detector."))}
    if set(shared) != expected_shared:
        missing, extra = sorted(expected_shared - set(shared)), sorted(set(shared) - expected_shared)
        raise Stage3TrainingError(f"Stage 2 encoder/detector key set differs (missing={missing[:3]}, extra={extra[:3]})")
    for key, value in shared.items():
        if not isinstance(value, torch.Tensor) or value.shape != before[key].shape or value.dtype != before[key].dtype:
            raise Stage3TrainingError(f"Stage 2 shared tensor shape/dtype differs: {key}")
    merged = dict(before)
    merged.update({key: value.detach().clone() for key, value in shared.items()})
    model.load_state_dict(merged, strict=True)
    after = model.state_dict()
    if any(not torch.equal(after[key], value) for key, value in descriptor.items()):
        raise Stage3TrainingError("Stage 2 transfer changed one or more seeded descriptor tensors")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise Stage3TrainingError("all Stage 3 model parameters must be trainable")
    return model, _state_sha256(model.state_dict())

def _stage3_forward_loss(model: SuperPoint, batch: dict[str, Any],
                         device: torch.device) -> dict[str, torch.Tensor]:
    """Apply the frozen view order and objective without an optimizer."""
    view0 = batch["image"].to(device, dtype=torch.float32, non_blocking=True).contiguous()
    view1 = batch["warped_image"].to(device, dtype=torch.float32, non_blocking=True).contiguous()
    target0 = batch["keypoint_map"].to(device, dtype=torch.float32, non_blocking=True)
    target1 = batch["warped_keypoint_map"].to(device, dtype=torch.float32, non_blocking=True)
    valid0 = batch["valid_mask"].to(device, dtype=torch.float32, non_blocking=True)
    valid1 = batch["warped_valid_mask"].to(device, dtype=torch.float32, non_blocking=True)
    common_pixels = batch["descriptor_valid_mask"].to(device, dtype=torch.bool, non_blocking=True)
    homography = batch["homography"].to(device, dtype=torch.float32, non_blocking=True)
    expected_pixels = (view0.shape[0], 1, *view0.shape[-2:])
    if view0.shape != view1.shape or tuple(view0.shape) != expected_pixels:
        raise Stage3TrainingError("Stage 3 pair images must have matching grayscale BCHW shapes")
    if tuple(target0.shape) not in ((view0.shape[0], *view0.shape[-2:]), expected_pixels):
        raise Stage3TrainingError("Stage 3 view0 keypoint raster shape mismatch")
    if tuple(target1.shape) not in ((view0.shape[0], *view0.shape[-2:]), expected_pixels):
        raise Stage3TrainingError("Stage 3 view1 keypoint raster shape mismatch")
    if tuple(valid0.shape) != expected_pixels or tuple(valid1.shape) != expected_pixels:
        raise Stage3TrainingError("Stage 3 geometric validity shape mismatch")
    if homography.shape != (view0.shape[0], 3, 3) or homography.dtype != torch.float32:
        raise Stage3TrainingError("Stage 3 loss relative homography must be batched FP32")
    if common_pixels.shape != expected_pixels:
        raise Stage3TrainingError("Stage 3 descriptor common pixel mask shape mismatch")
    common_cells = detector_cells_valid(common_pixels)
    # Detector supervision remains all 1200 cells. Geometric validity is
    # reserved for descriptor common-target masking.
    supervision0 = torch.ones_like(valid0)
    supervision1 = torch.ones_like(valid1)
    # Do not concatenate the views: the frozen BN update order is view0→view1.
    output0 = model(view0)
    output1 = model(view1)
    return stage3_total_loss(
        output0["logits"], output1["logits"], target0, target1,
        supervision0, supervision1,
        output0["descriptors_raw"], output1["descriptors_raw"],
        homography, common_target_cells=common_cells)

def learning_rate(update, config):
    opt = config["optimizer"]
    if not 1 <= update <= opt["target_updates"]:
        raise ValueError("update outside schedule")
    flat, total = opt["flat_updates"], opt["target_updates"]
    base, minimum = opt["learning_rate"], opt["minimum_learning_rate"]
    if update <= flat:
        return base
    return minimum + 0.5 * (base - minimum) * (1.0 + math.cos(math.pi * (update - flat) / (total - flat)))


def _runtime(device, seed):
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed % (2**31 - 1))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return device


def _loader(dataset, config, start):
    opt, sampling = config["optimizer"], config["data"]["sampling"]
    workers = sampling["workers"]
    generator = torch.Generator(device="cpu").manual_seed(821)
    sampler = DrawSampler(len(dataset), opt["batch_size"], start, opt["target_updates"], config["seed"])
    options = dict(dataset=dataset, batch_size=opt["batch_size"], sampler=sampler,
                   generator=generator, num_workers=workers, drop_last=True,
                   pin_memory=bool(sampling["pin_memory"] and workers), collate_fn=stage3_pair_collate)
    if workers:
        options.update(prefetch_factor=2, persistent_workers=False, worker_init_fn=worker_init,
                       timeout=120, multiprocessing_context="spawn")
    return DataLoader(**options), generator


def _scheduler_state(update, config):
    total = config["optimizer"]["target_updates"]
    return {"completed_updates": update, "next_lr": learning_rate(update + 1, config) if update < total else None}


def _validate_state(model, optimizer, update, config, bn_baseline):
    used_lr = learning_rate(update, config) if update else config["optimizer"]["learning_rate"]
    if len(optimizer.param_groups) != 1:
        raise ValueError("Stage 3 requires one Adam parameter group")
    group = optimizer.param_groups[0]
    if (group["lr"] != used_lr or tuple(group["betas"]) != (0.9, 0.999) or group["eps"] != 1e-8
            or group["weight_decay"] != 0 or any(group.get(k) for k in
                ("amsgrad", "maximize", "capturable", "differentiable", "foreach", "fused", "decoupled_weight_decay"))):
        raise ValueError("Stage 3 Adam settings differ")
    parameters = list(model.parameters())
    if set(optimizer.state) != (set(parameters) if update else set()):
        raise ValueError("Stage 3 Adam state is incomplete")
    for parameter, state in optimizer.state.items():
        if set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["step"].item() != update:
            raise ValueError("Stage 3 Adam step differs")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            if value.shape != parameter.shape or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all()):
                raise ValueError("Stage 3 Adam moment differs")
    _finite_state(model, optimizer)
    counters = {k: int(v.item()) for k, v in model.state_dict().items() if k.endswith(".num_batches_tracked")}
    if counters != {k: v + 2 * update for k, v in bn_baseline.items()}:
        raise ValueError("Stage 3 BatchNorm counters differ")
    return used_lr


def _validate_resume(payload, model, optimizer, data, config, start):
    if payload.get("scheduler_state") != _scheduler_state(start, config):
        raise ValueError("Stage 3 scheduler state differs")
    state, reference = payload["model_state"], model.state_dict()
    if set(state) != set(reference) or any(
            not isinstance(state[k], torch.Tensor) or state[k].shape != v.shape or state[k].dtype != v.dtype
            for k, v in reference.items()):
        raise ValueError("Stage 3 model tensor shape or dtype differs")
    batch = config["optimizer"]["batch_size"]
    position = _draw_position(start, batch, data.identities)
    previous = list(DrawSampler(len(data), batch, start - 1, start, config["seed"])) if start else []
    position.update(last_optimizer_batch_draw_ids=[d for _, d in previous],
                    last_optimizer_batch_sample_ids=[data.identities[i] for i, _ in previous])
    if payload.get("draw_position") != position:
        raise ValueError("Stage 3 logical draw position differs")
    model.load_state_dict(state, strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    used_lr = _validate_state(model, optimizer, start, config, payload["initial_bn_counters"])
    if payload.get("learning_rate") != used_lr:
        raise ValueError("Stage 3 recorded learning rate differs")


def _source_hash():
    return package_source_hash(("cli_progress.py", "training/stage3_training.py", "training/stage3_geometry.py",
        "training/stage3_loss.py", "training/stage3_data.py", "training/stage3_recipe.py",
        "training/data.py", "training/checkpoint.py", "training/engine.py", "model.py",
        "geometry.py", "augmentation.py", "coco.py", "training/stage3_teacher.py", "_teacher_nms.py"))


def train_superpoint(*, data_root, teachers, output, initialize=None, resume=None,
                     config=None, device="cpu", stop_after=None, formal=False,
                     stage2_run=None, evidence=None, retain_threshold=None,
                     fixed_coco_cohort=False, progress=None):
    if (initialize is None) == (resume is None):
        raise ValueError("choose exactly one of initial weights and a checkpoint")
    if config is None and resume:
        saved, _ = load_full_checkpoint(resume, expected={"stage": "stage3_superpoint"})
        config = saved["config"]
    config = copy.deepcopy(config if config is not None else resolve_stage3_recipe())
    if not formal:
        config["profile"] = "custom"
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("device must be CPU or CUDA")
    if formal and (fixed_coco_cohort or config != resolve_stage3_recipe() or target.type != "cuda" or not stage2_run or not evidence):
        raise ValueError("formal training requires the frozen recipe, CUDA and verified Stage 2 and pilot inputs")
    if formal:
        from .stage3_pipeline import verify_formal_inputs
        verify_formal_inputs(stage2_run, evidence, teachers=teachers, image_root=data_root, progress=progress)
    target = _runtime(target, config["seed"])
    retain_threshold = _retain_threshold(teachers, evidence, retain_threshold)
    data = Stage3PairDataset(data_root, teachers, seed=config["seed"],
        retain_threshold=retain_threshold,
        photo_config=config["data"]["photometric"], formal=formal,
        fixed_coco_cohort=fixed_coco_cohort, progress=progress)
    opt = config["optimizer"]
    total, batch_size = opt["target_updates"], opt["batch_size"]
    source = _source_hash()
    payload, start = None, 0
    resume_sha256 = None
    if resume:
        resume_path = Path(resume).expanduser()
        resume_path = resume_path.parent.resolve() / resume_path.name
        payload, resume_sha256 = load_full_checkpoint(resume_path, expected={"stage": "stage3_superpoint",
            "model_type": "superpoint", "data_identity": data.identity, "device": str(target),
            "formal_recipe": formal})
        if payload.get("source_sha256") not in compatible_source_hashes("stage3_training", source):
            raise ValueError("checkpoint training source differs")
        # Fresh custom runs infer compatible channels from the initial weights.
        # Restore those channels when the caller supplied the default model recipe.
        if config["model"]["channels"] == [64, 64, 128, 128, 256]:
            config["model"]["channels"] = copy.deepcopy(payload["config"]["model"]["channels"])
        if payload.get("config_sha256") != sha256_value(payload["config"]) or payload["config"] != config:
            raise ValueError("resume configuration differs")
        start = payload["update"]
        if not 0 <= start < total:
            raise ValueError("checkpoint is outside the requested training range")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            model = SuperPoint(channels=config["model"]["channels"])
        model.load_state_dict(payload["model_state"], strict=True)
        initial_hash = payload["initial_state_sha256"]
        parent_hash = payload["initial_weights_sha256"]
        initial_model_type = payload.get("initial_weights_model_type")
        if initial_model_type is None:
            initial_model_type = ("magicpoint" if parent_hash ==
                                  data.manifest.get("parent_checkpoint_sha256") else "superpoint")
    else:
        parent = load_weights(initialize)
        if formal:
            from .stage3_pipeline import verified_stage2
            selected, _, _ = verified_stage2(stage2_run)
            if not isinstance(parent, MagicPoint) or _state_sha256(parent.state_dict()) != _state_sha256(selected.state_dict()):
                raise ValueError("formal initialization must match the selected Stage 2 MagicPoint")
        channels = list(parent.channels)
        if formal and channels != config["model"]["channels"]:
            raise ValueError("formal model channels differ")
        if channels != config["model"]["channels"]:
            config["model"]["channels"] = channels
            config["profile"] = "custom"
        if isinstance(parent, MagicPoint):
            model, _ = initialize_superpoint_from_magicpoint(parent, seed=config["seed"], channels=tuple(channels))
        else:
            model = parent
        initial_hash, parent_hash = _state_sha256(model.state_dict()), sha256_file(initialize)
        initial_model_type = "magicpoint" if isinstance(parent, MagicPoint) else "superpoint"
    if (not formal and initial_model_type == "magicpoint" and
            parent_hash != data.manifest.get("parent_checkpoint_sha256")):
        raise ValueError("Stage 3 initial weights differ from the teacher parent checkpoint")
    model.to(target, dtype=torch.float32, memory_format=torch.contiguous_format).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=opt["learning_rate"],
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)
    if payload:
        bn_baseline = payload["initial_bn_counters"]
        _validate_resume(payload, model, optimizer, data, config, start)
        restore_rng_state(payload["rng_state"], cuda=target.type == "cuda")
    else:
        bn_baseline = {k: int(v.item()) for k, v in model.state_dict().items()
                       if k.endswith(".num_batches_tracked")}
    if stop_after is not None and not start < stop_after <= total:
        raise ValueError("stop-after must be after the checkpoint and within the target")
    loader, generator = _loader(data, config, start)
    iterator = iter(loader)
    if payload and start and not torch.equal(generator.get_state(), payload["data_loader_generator_state"]):
        raise ValueError("resume loader generator state differs")
    if payload:
        restore_rng_state(payload["rng_state"], cuda=target.type == "cuda")
    out = Path(output).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    if resume:
        link_directory = out.resolve()
        parent_link = resume_path.parent / "resume_link.json"
        has_parent_link = parent_link.is_file()
        atomic_write_json(out / "resume_link.json", {
            "schema": "stage3_resume_link_v1",
            "checkpoint": os.path.relpath(resume_path, link_directory),
            "sha256": resume_sha256,
            "source_sha256": payload["source_sha256"],
            "update": start,
            "parent_resume_link": os.path.relpath(parent_link, link_directory) if has_parent_link else None,
            "parent_resume_link_sha256": sha256_file(parent_link) if has_parent_link else None,
        })
    resolved = {"schema_version": 1, "config": config, "device": str(target),
        "data_root": str(Path(data_root).absolute()), "teachers": str(Path(teachers).absolute()),
        "formal_recipe": formal, "fixed_coco_cohort": fixed_coco_cohort,
        "data_identity": data.identity, "source_sha256": source,
        "resume_sha256": resume_sha256,
        "initial_weights_sha256": parent_hash, "initial_weights_model_type": initial_model_type,
        "initial_state_sha256": initial_hash,
        "stage2_run": str(stage2_run) if stage2_run else None, "evidence": str(evidence) if evidence else None}
    atomic_write_json(out / "resolved_config.json", resolved)
    last_draws = payload["draw_position"]["last_optimizer_batch_draw_ids"] if payload else []
    last_samples = payload["draw_position"]["last_optimizer_batch_sample_ids"] if payload else []
    loss_window = list(payload.get("loss_window", [0.0, 0])) if payload else [0.0, 0]
    update = start
    run_id = payload["run_id"] if payload else uuid.uuid4().hex

    def save():
        used_lr = _validate_state(model, optimizer, update, config, bn_baseline)
        position = _draw_position(update, batch_size, data.identities)
        position.update(last_optimizer_batch_draw_ids=last_draws, last_optimizer_batch_sample_ids=last_samples)
        checkpoint = {"checkpoint_kind": "full_training_checkpoint", "stage": "stage3_superpoint",
            "model_type": "superpoint", "run_id": run_id, "update": update, "config": config,
            "config_sha256": sha256_value(config), "device": str(target), "data_identity": data.identity,
            "source_sha256": source, "formal_recipe": formal,
            "fixed_coco_cohort": fixed_coco_cohort, "initial_state_sha256": initial_hash,
            "initial_weights_sha256": parent_hash, "initial_weights_model_type": initial_model_type,
            "data_root": str(Path(data_root).absolute()),
            "teachers": str(Path(teachers).absolute()), "retain_threshold": retain_threshold,
            "stage2_run": str(Path(stage2_run).absolute()) if stage2_run else None,
            "evidence": str(Path(evidence).absolute()) if evidence else None, "model_state": {
                k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "scheduler_state": _scheduler_state(update, config),
            "learning_rate": used_lr, "initial_bn_counters": bn_baseline,
            "rng_state": capture_rng_state(cuda=target.type == "cuda"),
            "data_loader_generator_state": generator.get_state(), "draw_position": position,
            "loss_window": loss_window, "validation_loss": None}
        name = f"update-{update:08d}.pt"
        save_full_checkpoint(out / name, checkpoint)
        atomic_write_json(out / "run.json", {"status": "RUNNING", "updates": update, "checkpoint": name,
                                             "formal_recipe": formal})

    task = None
    if progress is not None:
        end = stop_after if stop_after is not None else total
        progress.note(f"Stage 3 SuperPoint training from update {start:,} to {end:,}")
        task = progress.task("Stage 3 SuperPoint training", end, unit="updates")
        task.resume_at(start)
    try:
        save()
        with (out / "training.jsonl").open("x") as logs, (out / "draws.jsonl").open("x") as draws:
            for batch in iterator:
                expected = list(range(update * batch_size, (update + 1) * batch_size))
                if batch["draw"].tolist() != expected:
                    raise ValueError("logical draw cursor mismatch")
                update += 1
                lr = learning_rate(update, config)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                result = _stage3_forward_loss(model, batch, target)
                if not bool(torch.isfinite(result["total"])):
                    raise FloatingPointError("nonfinite Stage 3 loss")
                result["total"].backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                    raise FloatingPointError("nonfinite Stage 3 gradients")
                optimizer.step()
                if task is not None:
                    task.update(update)
                last_draws, last_samples = expected, list(batch["sample_id"])
                draws.write(json.dumps({"update": update, "draw_ids": last_draws, "sample_ids": last_samples}) + "\n")
                loss_window[0] += float(result["total"].detach())
                loss_window[1] += 1
                if update % 100 == 0 or update == total:
                    logs.write(json.dumps({"update": update, "mean_training_loss": loss_window[0] / loss_window[1],
                                           "learning_rate_used": lr, "validation_performed": False}) + "\n")
                    logs.flush()
                    loss_window[:] = [0.0, 0]
                if update % 1000 == 0 or update == total or update == stop_after:
                    if progress is not None:
                        progress.note(f"Saving checkpoint at update {update:,}")
                    save()
                if update == stop_after:
                    break
        if progress is not None:
            progress.note(f"Saving training results at update {update:,} | Output: {out}")
        complete = update == total
        if complete:
            save_weights(model, out / "superpoint.pth")
        summary = {"status": "COMPLETED" if complete else "PAUSED", "updates": update,
                   "checkpoint": f"update-{update:08d}.pt", "formal_recipe": formal}
        atomic_write_json(out / "run.json", summary)
        if task is not None:
            task.finish("completed" if complete else "paused")
        return summary
    except BaseException:
        if task is not None:
            task.finish("failed")
        raise


def _retain_threshold(teachers, evidence, explicit=None):
    manifest = json.loads((Path(teachers) / "manifest.json").read_text())
    value = manifest.get("retain_threshold")
    if value is None and evidence:
        value = json.loads((Path(evidence) / "calibration/retain.json").read_text())["threshold"]
    if value is not None and explicit is not None and float(value) != float(explicit):
        raise ValueError("retain threshold differs from the teacher metadata")
    value = value if value is not None else explicit
    if value is None or not 0 < float(value) < 1:
        raise ValueError("teacher has no retain threshold, provide --retain-threshold")
    return float(value)
