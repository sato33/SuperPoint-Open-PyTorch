"""Portable, resumable HA100 teacher generation and calibration."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from .coco import (INPUT_HW, load_coco_stage2_cohorts, read_coco_stage2_image)
from .source_compatibility import compatible_source_hashes
from .storage import atomic_write_json, sha256_file, sha256_value, package_source_hash
from .cli_progress import progress_iter
from ._locking import LOCK_EX, LOCK_NB, flock
from .teachers import (TARGET_POINTS_PER_VIEW, calibrate_ha_threshold, ha100_score_map,
                       positive_nms_candidates, sample_ha_sequence)
from .training.engine import state_hash
from .weights import load_weights

def teacher_source_hash():
    return package_source_hash(("cli_progress.py", "teacher_data.py", "teachers.py", "_teacher_nms.py", "coco.py",
                                "geometry.py", "model.py", "inference.py"))


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def configure_device(device, *, formal=False, deterministic=False):
    if formal and deterministic:
        raise ValueError("formal execution uses the frozen cuDNN settings")
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"} or (formal and target.type != "cuda"):
        raise ValueError("formal HA100 requires CUDA, otherwise use CPU or CUDA")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        target = torch.device("cuda", target.index if target.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(target)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = deterministic
    torch.set_num_threads(1)
    return target


def backend_identity(target):
    return {"device_type": target.type, "dtype": "float32", "memory_format": "channels_last",
            "tf32_matmul": False, "tf32_cudnn": False, "autocast": False,
            "microbatch": 16, "observations": 100, "margin": 3,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if target.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
            "deterministic": torch.backends.cudnn.deterministic if target.type == "cuda" else False}


def _publish(path, writer):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _json_new(path, value):
    _publish(path, lambda stream: stream.write((json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()))


@contextmanager
def _locked(root):
    # Advisory locks are released by the OS after interruption.
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".generation.lock"
    if lock.is_symlink():
        raise ValueError("unsafe generation lock")
    with lock.open("a") as stream:
        flock(stream.fileno(), LOCK_EX | LOCK_NB)
        yield


def image_inventory(image_root, cohort, section, progress=None):
    root = Path(image_root).expanduser().absolute()
    if not root.is_dir():
        raise ValueError(f"image directory not found: {root}")
    if cohort == "formal":
        fixed = load_coco_stage2_cohorts()
        rows = [dict(r) for r in getattr(fixed, section)]
    elif cohort == "custom":
        rows = []
        paths = sorted(root.rglob("*"))
        for path in progress_iter(paths, progress, "Inventorying Stage 2 input paths", len(paths)):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                rel = path.relative_to(root).as_posix()
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"unsafe image: {path}")
                rows.append({"image_id": rel, "relative_path": rel, "image_sha256": sha256_file(path)})
    else:
        raise ValueError("cohort must be formal or custom")
    if not rows:
        raise ValueError("image inventory is empty")
    return root, rows


def _model(weights, target):
    model = load_weights(weights, expected_model_type="magicpoint").float().to(
        target, memory_format=torch.channels_last).eval()
    return model, state_hash(model.state_dict())


def verify_formal_parent(path, model_hash):
    """Check an explicitly supplied Stage 1 terminal checkpoint against the teacher."""
    if path is None:
        raise ValueError("formal teachers require --parent-checkpoint")
    from .training.checkpoint import load_full_checkpoint
    payload, digest = load_full_checkpoint(path, expected={
        "stage": "stage1_magicpoint", "model_type": "magicpoint", "update": 50000})
    if (not (payload.get("formal_recipe") is True or payload.get("mode") == "formal")
            or payload.get("draw_position", {}).get("logical_draw_cursor") != 3200000
            or state_hash(payload["model_state"]) != model_hash):
        raise ValueError("teacher weights do not match a formal Stage 1 terminal checkpoint")
    return digest


def _read_image(root, row, target):
    path = root / row["relative_path"]
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe image path")
    if sha256_file(path) != row["image_sha256"]:
        raise ValueError(f"image hash mismatch: {row['image_id']}")
    return read_coco_stage2_image(path)[None].to(target, memory_format=torch.channels_last)


def calibrate_teachers(*, image_root, weights, output, cohort="custom", device="cpu",
                       target_points_per_view=None, deterministic=False, parent_checkpoint=None,
                       progress=None):
    target = configure_device(device, formal=cohort == "formal", deterministic=deterministic)
    root, rows = image_inventory(image_root, cohort, "calibration", progress=progress)
    desired = TARGET_POINTS_PER_VIEW if target_points_per_view is None else float(target_points_per_view)
    if cohort == "formal" and desired != TARGET_POINTS_PER_VIEW:
        raise ValueError("formal calibration target is fixed")
    output = Path(output).expanduser()
    if os.path.lexists(output):
        raise FileExistsError(output)
    model, model_hash = _model(weights, target)
    parent_sha = verify_formal_parent(parent_checkpoint, model_hash) if cohort == "formal" else None
    candidates, evidence = [], []
    for row in progress_iter(rows, progress, "Stage 2 teacher calibration", len(rows)):
        transforms, seed, digest = sample_ha_sequence(row["image_id"], require_coco=cohort == "formal")
        if cohort == "formal" and (seed != int(row["ha_seed"]) or digest != row["homography_sequence_sha256"]):
            raise ValueError("frozen HA sequence differs")
        scores, coverage = ha100_score_map(model, _read_image(root, row, target), transforms.to(target))
        _, values = positive_nms_candidates(scores)
        candidates.append(values.cpu())
        evidence.append({"image_id": row["image_id"], "image_sha256": row["image_sha256"],
                         "ha_seed": seed, "homography_sequence_sha256": digest,
                         "candidates": len(values), "coverage_mean_observations": float(coverage.mean())})
    if progress is not None:
        progress.note(f"Selecting Stage 2 threshold and writing calibration | Output: {output}")
    result = calibrate_ha_threshold(candidates, target_points_per_view=desired, views=len(rows))
    receipt = {"schema_version": 1, "kind": "ha100_calibration", "cohort": cohort,
               "parent_state_sha256": model_hash, "parent_weights_sha256": sha256_file(weights),
               "formal_parent_checkpoint_sha256": parent_sha, "source_sha256": teacher_source_hash(),
               "backend": backend_identity(target), "calibration": result, "images": evidence}
    output.parent.mkdir(parents=True, exist_ok=True)
    _json_new(output, receipt)
    return receipt


def _label_record(path, name, row, seed, sequence, identity, threshold):
    if path.is_symlink() or not path.is_file() or path.parent.is_symlink():
        raise ValueError(f"unsafe teacher label: {path}")
    with np.load(path, allow_pickle=False) as label:
        points, scores = label["points"], label["scores"]
        expected = {"image_id": row["image_id"], "coordinate_order": "xy", "ha_seed": seed,
                    "homography_sequence_sha256": sequence, "input_image_sha256": row["image_sha256"],
                    "parent_checkpoint_sha256": identity["parent_weights_sha256"],
                    "calibration_sha256": identity["calibration_sha256"] or "",
                    "inference_backend_sha256": identity["backend_sha256"]}
        if any(label[k].item() != v for k, v in expected.items()):
            raise ValueError(f"teacher lineage mismatch: {row['image_id']}")
        if (points.dtype != np.uint16 or points.ndim != 2 or points.shape[1] != 2
                or scores.dtype != np.float32 or scores.shape != (len(points),)
                or not np.isfinite(scores).all() or np.any(scores <= 0) or np.any(scores > 1)
                or np.any(scores < np.float32(threshold)) or np.any(scores[:-1] < scores[1:])
                or len(np.unique(points, axis=0)) != len(points)
                or np.any(points[:, 0] >= 320) or np.any(points[:, 1] >= 240)):
            raise ValueError(f"invalid teacher coordinates or scores: {row['image_id']}")
        count = int(label["positive_nms_candidates"].item())
        fraction = float(label["coverage_fraction"].item())
        mean = float(label["coverage_mean_observations"].item())
        if not len(points) <= count <= 76800 or fraction != 1 or not 1 <= mean <= 100:
            raise ValueError(f"invalid teacher coverage: {row['image_id']}")
    return {"image_id": row["image_id"], "file": name, "sha256": sha256_file(path),
            "input_image_sha256": row["image_sha256"], "ha_seed": seed,
            "homography_sequence_sha256": sequence, "inference_backend_sha256": identity["backend_sha256"],
            "teacher_points": len(points), "empty_teacher": not len(points), "positive_nms_candidates": count}


def generate_teachers(*, image_root, weights, output, cohort="custom", device="cpu",
                      calibration=None, threshold=None, resume=False, deterministic=False, limit=None,
                      parent_checkpoint=None, progress=None):
    if (calibration is None) == (threshold is None):
        raise ValueError("specify exactly one of calibration or threshold")
    if cohort == "formal" and (calibration is None or limit is not None):
        raise ValueError("formal generation requires full cohort and formal calibration")
    target = configure_device(device, formal=cohort == "formal", deterministic=deterministic)
    root, rows = image_inventory(image_root, cohort, "training", progress=progress)
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    model, model_hash = _model(weights, target)
    parent_sha = verify_formal_parent(parent_checkpoint, model_hash) if cohort == "formal" else None
    backend = backend_identity(target)
    calibration_hash = None
    source = teacher_source_hash()
    if calibration is not None:
        receipt = json.loads(Path(calibration).read_text())
        if (receipt.get("kind") != "ha100_calibration" or receipt.get("source_sha256") not in
                compatible_source_hashes("stage2_teacher", source)
                or receipt.get("parent_state_sha256") != model_hash
                or receipt.get("backend") != backend or (cohort == "formal" and
                (receipt.get("cohort") != "formal" or receipt.get("formal_parent_checkpoint_sha256") != parent_sha))):
            raise ValueError("calibration model, backend or cohort mismatch")
        if cohort == "formal":
            fixed = load_coco_stage2_cohorts().calibration
            evidence = receipt.get("images", [])
            if ([(r.get("image_id"), r.get("image_sha256"), r.get("ha_seed"), r.get("homography_sequence_sha256"))
                 for r in evidence] != [(r["image_id"], r["image_sha256"], int(r["ha_seed"]),
                                         r["homography_sequence_sha256"]) for r in fixed]
                    or receipt["calibration"].get("target_total_points") != 52141):
                raise ValueError("formal calibration cohort or target differs")
        threshold = receipt["calibration"]["threshold_probability"]
        calibration_hash = sha256_file(calibration)
    threshold = float(np.float32(threshold))
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be finite and in (0,1]")
    identity = {"cohort": cohort, "source_sha256": source,
                "formal_parent_checkpoint_sha256": parent_sha, "parent_state_sha256": model_hash,
                "parent_weights_sha256": sha256_file(weights), "backend": backend,
                "backend_sha256": sha256_value(backend), "calibration_sha256": calibration_hash,
                "threshold": threshold, "inventory_sha256": sha256_value(rows)}
    out = Path(output).expanduser().absolute()
    with _locked(out):
        journal_path, manifest_path = out / "generation_journal.json", out / "manifest.json"
        if os.path.lexists(manifest_path):
            raise FileExistsError("completed teachers are protected")
        if journal_path.is_symlink() or (out / "labels").is_symlink():
            raise ValueError("unsafe generation directory")
        if journal_path.exists():
            if not resume:
                raise ValueError("partial generation exists; use resume")
            journal = json.loads(journal_path.read_text())
            if journal.get("identity") != identity or journal.get("status") != "INCOMPLETE":
                raise ValueError("generation resume identity differs")
            records = journal["labels"]
        else:
            if resume or (out / "labels").exists():
                raise ValueError("no resumable generation journal")
            records = []
            journal = {"schema_version": 1, "status": "INCOMPLETE", "identity": identity, "labels": records}
            atomic_write_json(journal_path, journal)
        (out / "labels").mkdir(exist_ok=True)
        if len(records) > len(rows):
            raise ValueError("invalid journal cursor")
        cursor = len(records)
        if progress is not None and cursor:
            progress.note(f"Resuming Stage 2 teachers: verifying {cursor:,} recorded labels")
        for i, row in enumerate(progress_iter(rows, progress, "Stage 2 teacher verification and generation", len(rows))):
            transforms, seed, sequence = sample_ha_sequence(row["image_id"], require_coco=cohort == "formal")
            if cohort == "formal" and (seed != int(row["ha_seed"]) or sequence != row["homography_sequence_sha256"]):
                raise ValueError("frozen HA sequence differs")
            name = "labels/" + (row["image_id"] if cohort == "formal" else hashlib.sha256(
                row["image_id"].encode()).hexdigest()) + ".npz"
            path = out / name
            if i < len(records):
                if records[i] != _label_record(path, name, row, seed, sequence, identity, threshold):
                    raise ValueError("journal label differs")
                continue
            if os.path.lexists(path):
                if not resume:
                    raise ValueError("unregistered label exists")
            else:
                image = _read_image(root, row, target)
                dense, coverage = ha100_score_map(model, image, transforms.to(target))
                points, scores = positive_nms_candidates(dense)
                keep = scores >= threshold
                arrays = dict(points=points[keep].cpu().numpy().astype(np.uint16),
                              scores=scores[keep].cpu().numpy().astype(np.float32),
                              coordinate_order=np.asarray("xy"), image_id=np.asarray(row["image_id"]),
                              ha_seed=np.asarray(seed, np.int64), homography_sequence_sha256=np.asarray(sequence),
                              parent_checkpoint_id=np.asarray(model_hash), calibration_id=np.asarray(calibration_hash or "explicit"),
                              parent_checkpoint_sha256=np.asarray(identity["parent_weights_sha256"]),
                              calibration_sha256=np.asarray(calibration_hash or ""),
                              inference_backend_sha256=np.asarray(identity["backend_sha256"]),
                              input_image_sha256=np.asarray(row["image_sha256"]),
                              positive_nms_candidates=np.asarray(len(scores), np.int32),
                              coverage_fraction=np.asarray(float((coverage > 0).float().mean()), np.float32),
                              coverage_mean_observations=np.asarray(float(coverage.mean()), np.float32))
                _publish(path, lambda stream: np.savez_compressed(stream, **arrays))
            records.append(_label_record(path, name, row, seed, sequence, identity, threshold))
            if len(records) % 100 == 0 or len(records) == len(rows):
                atomic_write_json(journal_path, journal)
        if progress is not None:
            progress.note(f"Writing Stage 2 teacher manifest | Output: {out}")
        manifest = {"schema_version": 1, "status": "COMPLETED",
                    "dataset_id": "coco_train2014_stage2_v1" if cohort == "formal" else "custom_stage2_v1",
                    "cohort": cohort, "source_sha256": identity["source_sha256"],
                    "image_count": len(records), "labels": records,
                    "parent_state_sha256": model_hash, "formal_parent_checkpoint_sha256": parent_sha,
                    "parent_weights_sha256": identity["parent_weights_sha256"],
                    "calibration_threshold": threshold, "calibration_sha256": calibration_hash,
                    "inference_backend": backend, "inference_backend_sha256": identity["backend_sha256"],
                    "inventory_sha256": identity["inventory_sha256"],
                    "empty_teacher_count": sum(r["empty_teacher"] for r in records),
                    "teacher_point_count": sum(r["teacher_points"] for r in records)}
        if cohort == "formal":
            fixed = load_coco_stage2_cohorts()
            manifest.update(cohort_manifest_sha256=fixed.manifest_sha256,
                            training_id_order_sha256=fixed.manifest["training"]["id_order_sha256"])
        _json_new(manifest_path, manifest)
        journal["status"] = "COMPLETED"
        journal["manifest_sha256"] = sha256_file(manifest_path)
        atomic_write_json(journal_path, journal)
    return manifest
