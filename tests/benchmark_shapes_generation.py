"""Measure Shapes generation throughput and per-stage costs on a representative slice.

Run from the repository root with the test/development environment:
    python tests/benchmark_shapes_generation.py --workers 1 2 4 8 12 --fraction 0.01

The reduced counts preserve the formal per-primitive and per-split ratios. The temporary
benchmark outputs are removed automatically; they are not valid datasets.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import psutil

from superpoint_open import shapes
from superpoint_open.cli_progress import Progress
from superpoint_open.storage import atomic_write_json, sha256_file, sha256_value


class ProcessTreeMeter:
    """Sample aggregate CPU time and resident memory for the parent and its children."""

    def __init__(self, interval: float = 0.05):
        self.process = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.cpu_by_pid: dict[int, float] = {}
        self.cpu_baseline: dict[int, float] = {}
        self.peak_rss = 0
        self.thread = threading.Thread(target=self._sample, daemon=True)

    @staticmethod
    def _cpu_seconds(process) -> float:
        try:
            times = process.cpu_times()
            return times.user + times.system
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0.0

    def _sample(self):
        while not self.stop_event.is_set():
            members = [self.process]
            try:
                members.extend(self.process.children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            rss = 0
            for member in members:
                try:
                    rss += member.memory_info().rss
                    cpu_seconds = self._cpu_seconds(member)
                    self.cpu_baseline.setdefault(member.pid, cpu_seconds)
                    self.cpu_by_pid[member.pid] = cpu_seconds
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_rss = max(self.peak_rss, rss)
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread.start()

    def finish(self, elapsed: float) -> dict[str, float]:
        self.stop_event.set()
        self.thread.join()
        cpu_seconds = sum(max(0.0, value - self.cpu_baseline.get(pid, value))
                          for pid, value in self.cpu_by_pid.items())
        cores_used = cpu_seconds / elapsed if elapsed else 0.0
        logical_cpus = os.cpu_count() or 1
        return {
            "cpu_cores_used": cores_used,
            "cpu_percent_of_machine": 100.0 * cores_used / logical_cpus,
            "peak_process_tree_rss_mib": self.peak_rss / (1024 * 1024),
        }


def _counts_at_fraction(config, fraction: float):
    formal = shapes._split_counts(config, False)
    return {
        split: {name: max(1, int(value * fraction)) if value else 0
                for name, value in values.items()}
        for split, values in formal.items()
    }


def _verify_scaled_output(root: Path) -> float:
    started = time.perf_counter()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        if sha256_file(root / row["image"]) != row["image_sha256"]:
            raise ValueError(f"image SHA mismatch: {row['image']}")
        if sha256_file(root / row["gt"]) != row["gt_sha256"]:
            raise ValueError(f"NPZ SHA mismatch: {row['gt']}")
    return time.perf_counter() - started


def _run_pre_progress_serial_loop(root: Path, config, counts) -> float:
    """Time the pre-progress inline loop retained in the parent revision."""
    height, width = config["image_size_hw"]
    out_h, out_w = config["output_size_hw"]
    params = config["generation"]["params"]
    rows = {split: [] for split in shapes.SPLITS}
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "dataset_id": config["dataset_id"], "status": "IN_PROGRESS",
        "complete": False, "generation_mode": "formal", "generator_config": config,
        "config_sha256": sha256_value(config), "seed": config["seed"],
        "primitives_in_generation_order": list(shapes.PRIMITIVES),
        "image_size_hw": config["image_size_hw"], "output_size_hw": config["output_size_hw"],
        "ground_truth": shapes._GT_CONTRACT, "splits": {split: [] for split in shapes.SPLITS},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "opencv": cv2.__version__},
    }
    started = time.perf_counter()
    atomic_write_json(root / "manifest.json", manifest)
    for primitive_index, name in enumerate(shapes.PRIMITIVES):
        for split_index, split in enumerate(shapes.SPLITS):
            for draw in range(counts[split][name]):
                seed = (config["seed"] + primitive_index * 1000003
                        + split_index * 100003 + draw) % (2**31 - 1)
                shapes.synthetic_primitives.set_random_state(np.random.RandomState(seed))
                cv2.setRNGSeed(seed)
                image = shapes.synthetic_primitives.generate_background(
                    (height, width), **params.get("generate_background", {}))
                points = np.asarray(getattr(shapes.synthetic_primitives, name)(
                    image, **params.get(name, {})), dtype=np.float32).reshape(-1, 2)
                image = cv2.GaussianBlur(image, tuple(config["blur"]["kernel_hw"]),
                                         float(config["blur"]["sigma"]))
                image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                points = shapes.resize_ground_truth(points, (height, width), (out_h, out_w))
                sample = f"{split}/{name}/{draw:06d}"
                image_path, label_path = root / (sample + ".png"), root / (sample + ".npz")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(image_path), image):
                    raise OSError(f"Cannot write {image_path}")
                np.savez_compressed(label_path, points=points.astype(np.float32, copy=False),
                                    coordinate_order="xy")
                rows[split].append({
                    "sample_id": sample, "split": split, "primitive": name, "draw_id": draw,
                    "sample_seed": seed, "image": sample + ".png", "gt": sample + ".npz",
                    "image_sha256": sha256_file(image_path), "gt_sha256": sha256_file(label_path),
                    **shapes.rasterize_ground_truth(points, (out_h, out_w)),
                })
    for split in shapes.SPLITS:
        np.random.default_rng(config["seed"]).shuffle(rows[split])
    manifest["splits"] = {split: [row["image"] for row in rows[split]] for split in shapes.SPLITS}
    manifest["split_sha256"] = {split: sha256_value(manifest["splits"][split])
                                for split in shapes.SPLITS}
    manifest["counts"] = {split: len(rows[split]) for split in shapes.SPLITS}
    manifest["files"] = [row for split in shapes.SPLITS for row in rows[split]]
    manifest.update(status="COMPLETE", complete=True)
    atomic_write_json(root / "manifest.json", manifest)
    return time.perf_counter() - started


def _profile_stages(config, root: Path, repeats: int) -> dict[str, dict[str, float]]:
    """Time generation, conversion, labels, compression, writes and hashing separately."""
    height, width = config["image_size_hw"]
    out_h, out_w = config["output_size_hw"]
    params = config["generation"]["params"]
    times = {name: {stage: 0.0 for stage in (
        "background", "drawing", "image_transform", "teacher_points",
        "png_encode", "png_save", "npz_encode", "npz_save", "file_hash")}
        for name in shapes.PRIMITIVES}
    records = []
    root.mkdir(parents=True, exist_ok=True)
    for primitive_index, name in enumerate(shapes.PRIMITIVES):
        for draw in range(repeats):
            seed = (config["seed"] + primitive_index * 1000003 + draw) % (2**31 - 1)
            shapes.synthetic_primitives.set_random_state(np.random.RandomState(seed))
            cv2.setRNGSeed(seed)
            started = time.perf_counter()
            image = shapes.synthetic_primitives.generate_background(
                (height, width), **params.get("generate_background", {}))
            times[name]["background"] += time.perf_counter() - started

            started = time.perf_counter()
            points = np.asarray(getattr(shapes.synthetic_primitives, name)(
                image, **params.get(name, {})), dtype=np.float32).reshape(-1, 2)
            times[name]["drawing"] += time.perf_counter() - started

            started = time.perf_counter()
            image = cv2.GaussianBlur(image, tuple(config["blur"]["kernel_hw"]),
                                     float(config["blur"]["sigma"]))
            image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            times[name]["image_transform"] += time.perf_counter() - started

            started = time.perf_counter()
            points = shapes.resize_ground_truth(points, (height, width), (out_h, out_w))
            raster = shapes.rasterize_ground_truth(points, (out_h, out_w))
            times[name]["teacher_points"] += time.perf_counter() - started

            image_path = root / f"{name}-{draw:06d}.png"
            label_path = root / f"{name}-{draw:06d}.npz"
            started = time.perf_counter()
            ok, encoded_image = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"Cannot encode {image_path}")
            image_bytes = encoded_image.tobytes()
            times[name]["png_encode"] += time.perf_counter() - started
            started = time.perf_counter()
            image_path.write_bytes(image_bytes)
            times[name]["png_save"] += time.perf_counter() - started

            started = time.perf_counter()
            archive = io.BytesIO()
            np.savez_compressed(archive, points=points.astype(np.float32, copy=False),
                                coordinate_order="xy")
            label_bytes = archive.getvalue()
            times[name]["npz_encode"] += time.perf_counter() - started
            started = time.perf_counter()
            label_path.write_bytes(label_bytes)
            times[name]["npz_save"] += time.perf_counter() - started

            started = time.perf_counter()
            image_hash = sha256_file(image_path)
            label_hash = sha256_file(label_path)
            times[name]["file_hash"] += time.perf_counter() - started
            records.append({"image": image_path.name, "gt": label_path.name,
                            "image_sha256": image_hash, "gt_sha256": label_hash,
                            "sample_seed": seed, **raster})

    manifest_path = root / "profile-manifest.json"
    started = time.perf_counter()
    atomic_write_json(manifest_path, {"files": records})
    manifest_seconds = time.perf_counter() - started
    for name in times:
        for stage in times[name]:
            times[name][stage] = 1000.0 * times[name][stage] / repeats
    times["_summary"] = {"manifest_write_ms_total": manifest_seconds * 1000,
                         "samples_profiled": len(records)}
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    parser.add_argument("--fraction", type=float, default=0.01,
                        help="Fraction of each formal primitive/split count to generate")
    parser.add_argument("--profile-repeats", type=int, default=20)
    parser.add_argument("--runs", type=int, default=1,
                        help="Repeat each worker/progress condition to estimate run-to-run variation")
    parser.add_argument("--progress", action="store_true", help="Include throttled progress updates")
    parser.add_argument("--compare-legacy", action="store_true",
                        help="Also time the pre-progress serial sample loop")
    args = parser.parse_args()
    if (not 0 < args.fraction <= 1 or args.profile_repeats < 1 or args.runs < 1
            or any(w < 1 for w in args.workers)):
        parser.error("fraction must be in (0, 1], runs, profile-repeats and workers must be positive")

    config = shapes.load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml")
    counts = _counts_at_fraction(config, args.fraction)
    sample_count = sum(sum(values.values()) for values in counts.values())
    print(json.dumps({"benchmark": "formal-ratio-reduced", "fraction": args.fraction,
                      "samples": sample_count, "logical_cpus": os.cpu_count(),
                      "workers": args.workers}, ensure_ascii=False))

    original_counts = shapes._split_counts
    original_verify = shapes.verify_shapes_manifest
    shapes._split_counts = lambda _config, _fixture: counts
    # The scaled manifest intentionally has fewer entries than the formal recipe.
    shapes.verify_shapes_manifest = lambda *_args, **_kwargs: {}
    rates_by_workers: dict[int, list[float]] = {}
    baseline_output = None
    baseline_manifest = None
    try:
        with tempfile.TemporaryDirectory(prefix="shapes-bench-", dir=ROOT / "data") as directory:
            root = Path(directory)
            if args.compare_legacy:
                legacy_meter = ProcessTreeMeter()
                legacy_meter.start()
                legacy_started = time.perf_counter()
                _run_pre_progress_serial_loop(root / "pre-progress", config, counts)
                legacy_seconds = time.perf_counter() - legacy_started
                legacy_machine = legacy_meter.finish(legacy_seconds)
                print(json.dumps({"mode": "pre-progress-serial", "seconds": legacy_seconds,
                                  "images_per_second": sample_count / legacy_seconds,
                                  **legacy_machine}, ensure_ascii=False))
            for workers in args.workers:
                for run in range(args.runs):
                    output = root / f"workers-{workers}-run-{run + 1}"
                    progress = Progress()
                    progress.enabled = args.progress
                    meter = ProcessTreeMeter()
                    meter.start()
                    started = time.perf_counter()
                    shapes.generate_shapes(output, config, workers=workers, progress=progress)
                    elapsed = time.perf_counter() - started
                    machine = meter.finish(elapsed)
                    verify_seconds = _verify_scaled_output(output)
                    current_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                    if baseline_manifest is None:
                        baseline_manifest = current_manifest
                        baseline_output = output
                        matches_serial = True
                    else:
                        previous = dict(baseline_manifest)
                        current = dict(current_manifest)
                        previous.pop("created_at_utc", None)
                        current.pop("created_at_utc", None)
                        matches_serial = previous == current
                        if matches_serial:
                            for row in current_manifest["files"]:
                                for relative in (row["image"], row["gt"]):
                                    if ((baseline_output / relative).read_bytes()
                                            != (output / relative).read_bytes()):
                                        matches_serial = False
                                        break
                                if not matches_serial:
                                    break
                    if not matches_serial:
                        raise ValueError(f"worker={workers} output differs from the serial baseline")
                    rates_by_workers.setdefault(workers, []).append(sample_count / elapsed)
                    print(json.dumps({"workers": workers, "run": run + 1,
                                      "progress_enabled": args.progress, "seconds": elapsed,
                                      "images_per_second": sample_count / elapsed,
                                      "matches_serial_bytes": matches_serial,
                                      "verification_seconds": verify_seconds,
                                      **machine}, ensure_ascii=False))

            if rates_by_workers:
                baseline_rate = sum(rates_by_workers.get(1, next(iter(rates_by_workers.values())))) / len(
                    rates_by_workers.get(1, next(iter(rates_by_workers.values()))))
                print(json.dumps({"speedups_vs_one": {
                    str(workers): (sum(rates) / len(rates)) / baseline_rate
                    for workers, rates in rates_by_workers.items()}}, ensure_ascii=False))

            profile_dir = root / "stages"
            profile = _profile_stages(config, profile_dir, args.profile_repeats)
            print(json.dumps({"stage_profile_ms_per_sample": profile}, ensure_ascii=False))

            updates = sample_count
            stream = io.StringIO()
            task = Progress(stream=stream, interval=10**9).task("progress", updates)
            started = time.perf_counter()
            for completed in range(1, updates + 1):
                task.update(completed, "Train 0/0 | Validation 0/0 | Test 0/0")
            progress_seconds = time.perf_counter() - started
            print(json.dumps({"progress_update_seconds": progress_seconds,
                              "progress_updates": updates}, ensure_ascii=False))
    finally:
        shapes._split_counts = original_counts
        shapes.verify_shapes_manifest = original_verify


if __name__ == "__main__":
    main()
