"""Synthetic Shapes generation and verification using the Stage 1 pixel convention."""
from __future__ import annotations

import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import secrets
import platform
import threading
from datetime import datetime, timezone
import time
from typing import Any

import cv2
import numpy as np
import yaml
import torch

from . import synthetic_primitives
from .geometry import resize_points_xy
from .paths import validate_relative_path
from .storage import atomic_write_json, sha256_file, sha256_value
from .cli_progress import progress_iter
from .download import _promote_noreplace

PRIMITIVES = ("draw_lines", "draw_polygon", "draw_multiple_polygons", "draw_ellipses",
              "draw_star", "draw_checkerboard", "draw_stripes", "draw_cube", "gaussian_noise")
SPLITS = ("training", "validation", "test")
_TRUNCATE_DEFAULTS = {name: 1.0 for name in PRIMITIVES}
_TRUNCATE_DEFAULTS.update(draw_ellipses=0.3, draw_stripes=0.2, gaussian_noise=0.1)
_GT_CONTRACT = {
    "convention": "half_pixel", "coordinate_order": "xy",
    "formula": "p_new = (p + 0.5) * scale_xy - 0.5",
    "bounds": "finite; 0 <= x <= width-1 and 0 <= y <= height-1 before rounding",
    "rounding": "numpy_rint_ties_to_even",
    "deduplication": "continuous points retained; duplicate integer pixels collapse in raster map",
    "cell_conflict": "phase8a_full_hard_ce_argmax_random_tie_break_v1",
    "out_of_bounds": "excluded_without_clamping",
}

_SHAPES_WORKER_CONFIG = None
_SHAPES_WORKER_STAGE = None
_SHAPES_RNG_LOCK = threading.Lock()


def default_shapes_workers() -> int:
    """Choose a conservative CPU worker count, leaving one logical CPU free."""
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    return max(1, min(8, available - 1))


def _initialize_shapes_worker(config: dict[str, Any], stage: str, *, limit_cv_threads: bool) -> None:
    global _SHAPES_WORKER_CONFIG, _SHAPES_WORKER_STAGE
    _SHAPES_WORKER_CONFIG = config
    _SHAPES_WORKER_STAGE = Path(stage)
    if limit_cv_threads:
        cv2.setNumThreads(1)


def _initialize_parallel_shapes_worker(config: dict[str, Any], stage: str) -> None:
    _initialize_shapes_worker(config, stage, limit_cv_threads=True)


def _generate_shapes_sample(job: tuple[int, str, int, str, int, int],
                            config: dict[str, Any] | None = None,
                            stage: str | Path | None = None) -> dict[str, Any]:
    """Generate and save one independently seeded sample in the staging tree."""
    primitive_index, name, split_index, split, draw, seed = job
    # Serial callers pass their state explicitly. Parallel workers use only the
    # process-local values installed by the spawn initializer.
    config = _SHAPES_WORKER_CONFIG if config is None else config
    stage = _SHAPES_WORKER_STAGE if stage is None else Path(stage)
    if config is None or stage is None:
        raise RuntimeError("Shapes worker was not initialized")
    height, width = config["image_size_hw"]
    out_h, out_w = config["output_size_hw"]
    params = config["generation"]["params"]

    # synthetic_primitives and OpenCV expose process-global RNG state. Keep
    # seeding and all random drawing in one critical section for concurrent
    # serial calls in the same process. Spawned workers have independent locks.
    with _SHAPES_RNG_LOCK:
        synthetic_primitives.set_random_state(np.random.RandomState(seed))
        cv2.setRNGSeed(seed)
        image = synthetic_primitives.generate_background(
            (height, width), **params.get("generate_background", {}))
        points = np.asarray(getattr(synthetic_primitives, name)(
            image, **params.get(name, {})), dtype=np.float32).reshape(-1, 2)
    image = cv2.GaussianBlur(image, tuple(config["blur"]["kernel_hw"]),
                             float(config["blur"]["sigma"]))
    image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    points = resize_ground_truth(points, (height, width), (out_h, out_w))
    sample = f"{split}/{name}/{draw:06d}"
    image_path = stage / (sample + ".png")
    label_path = stage / (sample + ".npz")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(image_path), image):
        raise OSError(f"Cannot write {image_path}")
    np.savez_compressed(label_path, points=points.astype(np.float32, copy=False),
                        coordinate_order="xy")
    return {
        "sample_id": sample, "split": split, "primitive": name, "draw_id": draw,
        "sample_seed": seed, "image": sample + ".png", "gt": sample + ".npz",
        "image_sha256": sha256_file(image_path), "gt_sha256": sha256_file(label_path),
        **rasterize_ground_truth(points, (out_h, out_w)),
    }


def _shape_jobs(config: dict[str, Any], counts: dict[str, dict[str, int]]):
    for primitive_index, name in enumerate(PRIMITIVES):
        for split_index, split in enumerate(SPLITS):
            for draw in range(counts[split][name]):
                seed = (config["seed"] + primitive_index * 1000003
                        + split_index * 100003 + draw) % (2**31 - 1)
                yield primitive_index, name, split_index, split, draw, seed


def _shape_label_relative_path(image: str) -> str:
    """Return the manifest label path using its platform-independent POSIX form."""
    return PurePosixPath(image).with_suffix(".npz").as_posix()


def _collect_shapes_results(jobs, rows, progress_task, split_labels, split_totals, *,
                            workers: int, config: dict[str, Any], stage: Path) -> None:
    """Consume jobs in order with a bounded process queue and aggregate progress here."""
    generated = 0
    split_generated = {split: 0 for split in SPLITS}
    last_progress = progress_task.started if progress_task is not None else 0.0

    def update_progress():
        if progress_task is not None:
            details = " | ".join(
                f"{split_labels[part]} {split_generated[part]:,}/{split_totals[part]:,}"
                for part in SPLITS)
            progress_task.update(generated, details)

    def record(row):
        nonlocal generated, last_progress
        rows[row["split"]].append(row)
        generated += 1
        split_generated[row["split"]] += 1
        if progress_task is not None:
            now = time.monotonic()
            finished = progress_task.total is not None and generated >= progress_task.total
            if finished or now - last_progress >= progress_task.progress.interval:
                update_progress()
                last_progress = now

    if workers == 1:
        try:
            for job in jobs:
                record(_generate_shapes_sample(job, config, stage))
        except BaseException:
            update_progress()
            raise
        return

    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_parallel_shapes_worker,
        initargs=(config, str(stage)),
    )
    pending = set()
    job_iter = iter(jobs)
    try:
        for _ in range(workers * 2):
            try:
                pending.add(executor.submit(_generate_shapes_sample, next(job_iter)))
            except StopIteration:
                break
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                record(future.result())
                try:
                    pending.add(executor.submit(_generate_shapes_sample, next(job_iter)))
                except StopIteration:
                    pass
    except BaseException:
        update_progress()
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


class _UniqueSafeLoader(yaml.SafeLoader):
    pass

def _unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result

_UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)

def load_shapes_config(path: str | Path | None = None) -> dict[str, Any]:
    target = (Path(path).expanduser() if path is not None else
              Path(__file__).parent / "recipes" / "shapes_half_pixel.yaml")
    try:
        values = yaml.load(target.read_text(encoding="utf-8"), Loader=_UniqueSafeLoader)
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise ValueError(f"cannot read Shapes config {target}: {error}") from error
    validate_shapes_config(values)
    return values

def validate_shapes_config(value: Any) -> None:
    required = {"schema_version", "dataset_id", "seed", "primitives", "image_size_hw",
                "output_size_hw", "blur", "resize", "generation", "expected_split_counts",
                "ground_truth", "output"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"Shapes config fields must be exactly {sorted(required)}")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("unsupported Shapes config schema_version")
    if value["dataset_id"] != "synthetic_shapes_half_pixel_v1" or type(value["seed"]) is not int or value["seed"] != 0:
        raise ValueError("unsupported formal Shapes dataset identity or seed")
    if value["primitives"] != list(PRIMITIVES):
        raise ValueError("formal Shapes config must use the frozen ordered set of nine primitives")
    for field in ("image_size_hw", "output_size_hw"):
        dims = value[field]
        if type(dims) is not list or len(dims) != 2 or any(type(i) is not int or i <= 0 for i in dims):
            raise ValueError(f"{field} must contain two positive integers")
    if value["image_size_hw"] != [960, 1280] or value["output_size_hw"] != [120, 160]:
        raise ValueError("formal Shapes dimensions differ from the frozen Stage 1 recipe")
    if value["blur"] != {"kind": "gaussian", "kernel_hw": [21, 21], "sigma": 0.0}:
        raise ValueError("formal Shapes blur differs from the frozen Stage 1 recipe")
    if value["resize"] != {"interpolation": "INTER_LINEAR",
                            "coordinate_convention": "opencv_inter_linear_pixel_center_v1"}:
        raise ValueError("unsupported Shapes resize contract")
    generation = value["generation"]
    if not isinstance(generation, dict) or set(generation) != {"base_split_sizes", "truncate_by_primitive", "params"}:
        raise ValueError("invalid Shapes generation fields")
    base = generation["base_split_sizes"]
    if not isinstance(base, dict) or set(base) != set(SPLITS) or base != {"training": 10000, "validation": 200, "test": 500}:
        raise ValueError("formal Shapes base split sizes differ from the frozen recipe")
    truncate = generation["truncate_by_primitive"]
    if not isinstance(truncate, dict) or set(truncate) != {"draw_ellipses", "draw_stripes", "gaussian_noise"}:
        raise ValueError("formal Shapes truncation fields differ from the frozen recipe")
    for name, default in _TRUNCATE_DEFAULTS.items():
        observed = truncate.get(name, default)
        if type(observed) not in (int, float) or not 0 < observed <= 1 or observed != default:
            raise ValueError(f"unsupported truncation for {name}")
    counts = {split: sum(int(base[split] * truncate.get(name, 1.0)) for name in PRIMITIVES)
              for split in SPLITS}
    if value["expected_split_counts"] != counts or counts != {"training": 66000, "validation": 1320, "test": 3300}:
        raise ValueError("formal Shapes split counts do not resolve to 66,000/1,320/3,300")
    if value["ground_truth"] != {
        "convention": "half_pixel", "coordinate_order": "xy",
        "formula": "p_new = (p + 0.5) * scale_xy - 0.5",
        "bounds": "finite and 0 <= x <= W-1, 0 <= y <= H-1 before rounding",
        "rounding": "numpy_rint_ties_to_even", "out_of_bounds": "exclude_without_clamping",
        "pixel_duplicates": "collapse_only_when_rasterized",
        "cell_conflicts": "resolve_with_full_hard_ce_random_tie_break",
    }:
        raise ValueError("unsupported formal GT contract")
    output = value["output"]
    expected_output = {"relative_path": "data/synthetic_shapes/stage1_half_pixel_v1",
                       "grayscale": True, "image_extension": ".png", "labels_extension": ".npz",
                       "manifest_schema_version": 1}
    if output != expected_output:
        raise ValueError("unsupported Shapes output contract")
    params = generation["params"]
    if not isinstance(params, dict) or set(params) != {"generate_background", "draw_stripes", "draw_multiple_polygons"}:
        raise ValueError("invalid formal primitive parameter set")
    if params["generate_background"] != {"min_kernel_size": 150, "max_kernel_size": 500,
                                          "min_rad_ratio": 0.02, "max_rad_ratio": 0.031}:
        raise ValueError("background parameters differ from the frozen recipe")
    if params["draw_stripes"] != {"transform_params": [0.1, 0.1]}:
        raise ValueError("stripe parameters differ from the frozen recipe")
    if params["draw_multiple_polygons"] != {"kernel_boundaries": [50, 100]}:
        raise ValueError("polygon parameters differ from the frozen recipe")

def resize_ground_truth(points_xy: np.ndarray, source_hw: tuple[int, int], output_hw: tuple[int, int]) -> np.ndarray:
    """Apply the OpenCV pixel-center resize transform to continuous (x,y) points."""
    return resize_points_xy(points_xy, source_hw, output_hw)

def rasterize_ground_truth(points_xy: np.ndarray, output_hw: tuple[int, int]) -> dict[str, Any]:
    """Report bounds and collision counts in the frozen bounds→round→raster order."""
    points = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    height, width = output_hw
    finite = np.isfinite(points).all(axis=1)
    inside = finite & (points[:, 0] >= 0) & (points[:, 0] <= width - 1)
    inside &= (points[:, 1] >= 0) & (points[:, 1] <= height - 1)
    # np.rint and torch.round both use ties-to-even. Bounds are checked first.
    rounded = np.rint(points[inside]).astype(np.int64, copy=False)
    pixels = np.unique(rounded, axis=0) if len(rounded) else rounded.reshape(0, 2)
    cells = rounded // 8
    unique_cells = np.unique(cells, axis=0) if len(cells) else cells.reshape(0, 2)
    return {
        "continuous_gt_count": int(len(points)),
        "finite_gt_count": int(finite.sum()),
        "in_frame_gt_count": int(inside.sum()),
        "out_of_frame_gt_count": int((~inside).sum()),
        "rasterized_gt_count_before_pixel_dedup": int(len(rounded)),
        "unique_raster_pixels": int(len(pixels)),
        "pixel_collision_extra_points": int(len(rounded) - len(pixels)),
        "occupied_stride8_cells": int(len(unique_cells)),
        "cell_collision_extra_points": int(len(rounded) - len(unique_cells)),
    }

def _split_counts(config: dict[str, Any], fixture: bool) -> dict[str, dict[str, int]]:
    base = config["generation"]["base_split_sizes"]
    trunc = config["generation"]["truncate_by_primitive"]
    result = {}
    for split in SPLITS:
        result[split] = {
            name: min(1, int(base[split] * trunc.get(name, 1.0))) if fixture
            else int(base[split] * trunc.get(name, 1.0))
            for name in PRIMITIVES
        }
    return result


def generate_shapes(output: str | Path, config: dict[str, Any], *, fixture: bool = False,
                    progress=None, workers: int = 1) -> dict[str, Any]:
    """Generate in a fresh staging directory and publish without replacing existing data."""
    validate_shapes_config(config)
    if type(fixture) is not bool:
        raise TypeError("fixture must be bool")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    target = Path(output).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Shapes output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f".{target.name}.staging-{secrets.token_hex(8)}"
    stage.mkdir()
    counts = _split_counts(config, fixture)
    split_labels = {"training": "Train", "validation": "Validation", "test": "Test"}
    split_totals = {split: sum(counts[split].values()) for split in SPLITS}
    if progress is not None:
        progress.note("Shapes split totals: " + ", ".join(
            f"{split_labels[split]} 0/{split_totals[split]:,}" for split in SPLITS))
    rows = {split: [] for split in SPLITS}
    manifest = {
        "schema_version": 1, "dataset_id": config["dataset_id"], "status": "IN_PROGRESS",
        "complete": False, "generation_mode": "fixture" if fixture else "formal",
        "generator_config": config, "config_sha256": sha256_value(config),
        "seed": config["seed"], "primitives_in_generation_order": list(PRIMITIVES),
        "image_size_hw": config["image_size_hw"], "output_size_hw": config["output_size_hw"],
        "ground_truth": _GT_CONTRACT, "splits": {split: [] for split in SPLITS},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "opencv": cv2.__version__, "torch": str(torch.__version__)},
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(stage / "manifest.json", manifest)
    task = None
    try:
        jobs = _shape_jobs(config, counts)
        total = sum(split_totals.values())
        task = (progress.task("Generating Synthetic Shapes", total, unit="images")
                if progress is not None and progress.enabled else None)
        _collect_shapes_results(jobs, rows, task, split_labels, split_totals,
                                workers=workers, config=config, stage=stage)
        for split in SPLITS:
            rows[split].sort(key=lambda row: (PRIMITIVES.index(row["primitive"]), row["draw_id"]))
        if task is not None:
            task.finish()
        if progress is not None:
            progress.note("Saving Synthetic Shapes split lists and manifest")
        for split in SPLITS:
            np.random.default_rng(config["seed"]).shuffle(rows[split])
        manifest["splits"] = {s: [row["image"] for row in rows[s]] for s in SPLITS}
        manifest["split_sha256"] = {s: sha256_value(manifest["splits"][s]) for s in SPLITS}
        manifest["counts"] = {s: len(rows[s]) for s in SPLITS}
        manifest["files"] = [row for s in SPLITS for row in rows[s]]
        manifest.update(status="COMPLETE", complete=True)
        atomic_write_json(stage / "manifest.json", manifest)
        verify_shapes_manifest(stage, expected_convention="half_pixel", progress=progress)
        if progress is not None:
            progress.note(f"Publishing verified Synthetic Shapes | Output: {target}")
        _promote_noreplace(stage, target)
    except BaseException as error:
        if task is not None:
            if task.closed:
                progress.note(f"Synthetic Shapes dataset failed: {error}")
            else:
                task.finish("failed")
        manifest.update(status="FAILED_INCOMPLETE", complete=False,
                        failure={"type": type(error).__name__, "message": str(error)[:1000]})
        atomic_write_json(stage / "manifest.json", manifest)
        raise
    return {"path": str(target), "counts": manifest["counts"], "workers": workers,
            "manifest_sha256": sha256_file(target / "manifest.json")}


def verify_shapes_manifest(root: str | Path, *, expected_convention: str = "half_pixel",
                           progress=None) -> dict[str, Any]:
    """Verify split membership, file identities and hashes, including existing Stage 1 manifests."""
    root = Path(root)
    path = root / "manifest.json"
    if root.is_symlink() or not root.is_dir() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe Shapes manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("status") != "COMPLETE" or manifest.get("complete") is not True:
        raise ValueError("Shapes data generation is not complete")
    if (manifest.get("dataset_id") != "synthetic_shapes_half_pixel_v1"
            or expected_convention != "half_pixel"
            or manifest.get("ground_truth") != _GT_CONTRACT):
        raise ValueError("Shapes GT resize convention or dataset identity mismatch")
    config = manifest.get("generator_config")
    validate_shapes_config(config)
    if manifest.get("config_sha256") != sha256_value(config):
        raise ValueError("Shapes config SHA256 mismatch")
    if manifest.get("output_size_hw") != config["output_size_hw"]:
        raise ValueError("Shapes output dimensions differ from the generator configuration")
    mode = manifest.get("generation_mode")
    if mode not in ("fixture", "formal"):
        raise ValueError("Unknown Shapes generation mode")
    counts = _split_counts(config, mode == "fixture")
    expected_paths = {}
    for split in SPLITS:
        ordered = [f"{split}/{name}/{draw:06d}.png"
                   for name in PRIMITIVES for draw in range(counts[split][name])]
        np.random.default_rng(config["seed"]).shuffle(ordered)
        if (manifest.get("splits", {}).get(split) != ordered
                or manifest.get("counts", {}).get(split) != len(ordered)
                or manifest.get("split_sha256", {}).get(split) != sha256_value(ordered)):
            raise ValueError(f"Invalid Shapes {split} split or hash")
        expected_paths.update((name, split) for name in ordered)
    records = manifest.get("files")
    if not isinstance(records, list) or len(records) != len(expected_paths):
        raise ValueError("Incomplete Shapes file records")
    seen = set()
    for row in progress_iter(records, progress, "Verifying Synthetic Shapes files", len(records)):
        image = validate_relative_path(row["image"]).as_posix()
        label = validate_relative_path(row["gt"]).as_posix()
        if (image in seen or expected_paths.get(image) != row["split"]
                or label != _shape_label_relative_path(image)
                or row.get("sample_id") != image.removesuffix(".png")):
            raise ValueError("Invalid or duplicate Shapes file mapping")
        split, primitive, filename = image.split("/")
        draw = int(filename.removesuffix(".png"))
        seed = (config["seed"] + PRIMITIVES.index(primitive) * 1000003
                + SPLITS.index(split) * 100003 + draw) % (2**31 - 1)
        if (row.get("primitive") != primitive or row.get("draw_id") != draw
                or row.get("sample_seed") != seed):
            raise ValueError("Shapes sample identity differs from its path")
        seen.add(image)
        for name, key in ((image, "image_sha256"), (label, "gt_sha256")):
            item = root / name
            parent = item.parent
            while parent != root:
                if parent.is_symlink():
                    raise ValueError(f"Unsafe Shapes path: {parent}")
                parent = parent.parent
            if item.is_symlink() or not item.is_file() or sha256_file(item) != row.get(key):
                raise ValueError(f"Shapes file missing or SHA256 mismatch: {name}")
    return manifest
