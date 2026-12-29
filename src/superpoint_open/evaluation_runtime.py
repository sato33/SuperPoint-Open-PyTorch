"""Explicit CPU/CUDA inference timing for evaluation-only artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .evaluation import (canonical_sha256, ranked_points, sha256_file, resize_gray_long_edge,
                         mutual_nearest_matches)
from .evaluation_paths import evaluation_input_path
from .inference import sample_descriptors_at_points
from .model import SuperPoint
from .paths import DATASET_NAMES, RepositoryPaths, validate_relative_path
from .training.provenance import git_state, source_tree_sha256
from .weights import load_weights


class PerformanceEvaluationError(ValueError):
    """A performance request, checkpoint or timing record is invalid."""


FORMAL_PERFORMANCE_SCHEMA = "phase21_1r_performance_v1"
FORMAL_PERFORMANCE_PROTOCOL_ID = "phase21_1r_detector_and_pair_v1"
FORMAL_PERFORMANCE_CHECKPOINT_SHA256 = "fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72"
FORMAL_PERFORMANCE_IMAGE_SHA256 = (
    "0c94142a89a41170c070c8ab611b4a96349edd93e65af10c5ad52d372d72319d",
    "14203da9b499a9918d6d8e903d75f0ce41b3e887d29e54f9e929a4ad6fbe5c64",
)


def _read_performance_image(path, image_hw):
    if image_hw is None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    else:
        if len(image_hw) != 2 or min(image_hw) < 8 or any(int(v) % 8 for v in image_hw):
            raise PerformanceEvaluationError("image size must contain two positive multiples of 8")
        color = cv2.imread(str(path), cv2.IMREAD_COLOR)
        gray = None if color is None else cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise PerformanceEvaluationError("could not decode the performance image as grayscale uint8")
    resized = (cv2.resize(gray, (int(image_hw[1]), int(image_hw[0])), interpolation=cv2.INTER_LINEAR)
               if image_hw is not None else resize_gray_long_edge(gray)[0])
    return gray, resized


def _environment(device):
    cpu = platform.processor()
    try:
        with Path("/proc/cpuinfo").open() as stream:
            cpu = next((line.split(":", 1)[1].strip() for line in stream
                        if line.startswith("model name")), cpu)
    except OSError:
        pass
    gpu = None
    if device.type == "cuda":
        gpu = {"name": torch.cuda.get_device_name(device),
               "capability": list(torch.cuda.get_device_capability(device)),
               "driver_and_power_snapshot": None}
        try:
            snapshot = subprocess.run(["nvidia-smi",
                "--query-gpu=name,driver_version,power.limit,power.draw,utilization.gpu",
                "--format=csv,noheader"], capture_output=True, text=True, timeout=5, check=True)
            gpu["driver_and_power_snapshot"] = snapshot.stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__,
            "cuda_available": bool(torch.cuda.is_available()), "cuda_version": torch.version.cuda,
            "cpu": cpu, "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(), "opencv_threads": cv2.getNumThreads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "gpu": gpu, "power_snapshot_timing": "after measurement" if gpu else None}


def _display_path(path, root):
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def verify_performance_artifact(paths: RepositoryPaths | str | Path, output_path: str) -> dict[str, Any]:
    """Reopen the performance result and verify its completion sidecar."""
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    target = paths.artifact_path(output_path)
    manifest_target = target.with_name(target.name + ".manifest.json")
    if (target.is_symlink() or not target.is_file() or manifest_target.is_symlink()
            or not manifest_target.is_file()):
        raise PerformanceEvaluationError("performance result or completion manifest is missing or unsafe")
    try:
        report = json.loads(target.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PerformanceEvaluationError("performance result or completion manifest is unreadable") from error
    digest = sha256_file(target)
    if (not isinstance(report, dict) or not isinstance(manifest, dict)
            or manifest.get("schema") != "superpoint_performance_run_manifest_v2"
            or manifest.get("status") != "COMPLETED" or manifest.get("completion") is not True
            or manifest.get("run_id") != target.stem
            or manifest.get("output") != {"path": _display_path(target, paths.root),
                                           "sha256": digest}
            or report.get("schema") not in ("superpoint_performance_measurement_v2", FORMAL_PERFORMANCE_SCHEMA)
            or report.get("status") != "COMPLETED"
            or manifest.get("protocol_id") != report.get("protocol_id")
            or manifest.get("input_identity") != report.get("model_identity")
            or manifest.get("source_sha256") != report.get("source_sha256")
            or manifest.get("source_tree_sha256") != report.get("source_tree_sha256")
            or manifest.get("resolved_config", {}).get("compile_model") is not report.get("torch_compile")
            or manifest.get("fixture_only") != report.get("fixture_only")
            or manifest.get("optimizer_updates") != 0):
        raise PerformanceEvaluationError("performance completion identity or output SHA does not match")
    config = manifest.get("resolved_config")
    if (not isinstance(config, dict) or manifest.get("resolved_config_sha256") != canonical_sha256(config)
            or config.get("device") != report.get("device")
            or f"torch.{config.get('dtype')}" != report.get("precision")
            or any(config.get(key) != report.get(key) for key in
                   ("nms_size", "top_k", "threshold_inclusive", "warmup", "repeats"))
            or config.get("matching_nms_size", config.get("nms_size")) != report.get("matching_nms_size", report.get("nms_size"))
            or (manifest.get("mode") == "formal") != bool(report.get("formal_performance_claim"))):
        raise PerformanceEvaluationError("performance resolved configuration differs from report")
    if report["schema"] == FORMAL_PERFORMANCE_SCHEMA:
        if (manifest.get("mode") != "formal" or report["protocol_id"] != FORMAL_PERFORMANCE_PROTOCOL_ID
                or config.get("image_hw") != report.get("input_hw")
                or tuple(config.get(k) for k in ("nms_size", "matching_nms_size", "warmup", "repeats"))
                != (4, 8, 8, 30)):
            raise PerformanceEvaluationError("formal performance report settings differ")
        for name, nms, paired in (("detector_nms4", 4, False), ("matching_nms8", 8, True)):
            measurement = report.get(name)
            if (not isinstance(measurement, dict) or measurement.get("nms_size") != nms
                    or bool(measurement.get("matching_pair_hw")) != paired
                    or any(measurement.get(k) != report.get(k) for k in
                           ("warmup", "repeats", "model_identity", "input_hw", "torch_compile",
                            "device", "precision", "top_k", "threshold_inclusive"))):
                raise PerformanceEvaluationError(f"formal performance measurement differs: {name}")
    identity = report["model_identity"]
    if not manifest["fixture_only"]:
        checkpoint = evaluation_input_path(paths, identity["checkpoint_path"])
        if sha256_file(checkpoint) != identity["checkpoint_sha256"]:
            raise PerformanceEvaluationError("performance checkpoint changed")
        for field in ("image", "match_image"):
            name = identity.get(f"{field}_path")
            if name is not None:
                path, _ = _resolve_image_path(paths, name)
                if sha256_file(path) != identity.get(f"{field}_sha256"):
                    raise PerformanceEvaluationError("performance image changed")
    return {"status": "VERIFIED", "run_id": target.stem,
            "artifact_path": _display_path(target, paths.root),
            "artifact_sha256": digest, "fixture_only": bool(report.get("fixture_only"))}


def _resolve_image_path(paths: RepositoryPaths, image_path: str) -> tuple[Path, str]:
    relative = Path(image_path).expanduser()
    if (len(relative.parts) >= 3 and relative.parts[0] == "data"
            and relative.parts[1] in DATASET_NAMES and ".." not in relative.parts):
        relative = validate_relative_path(relative)
        dataset = relative.parts[1]
        root = paths.external_dataset_root(dataset)
        if root is None:
            raise PerformanceEvaluationError(f"explicit performance dataset is missing: {dataset}")
        target = root.joinpath(*relative.parts[2:])
        current = root
        for part in relative.parts[2:]:
            current = current / part
            if current.is_symlink():
                raise PerformanceEvaluationError("performance image path contains a child symlink")
        try:
            resolved = target.resolve(strict=True)
            if not resolved.is_relative_to(root.resolve()):
                raise ValueError("image resolves outside its dataset root")
        except (OSError, ValueError) as error:
            raise PerformanceEvaluationError("explicit performance image is missing or escapes dataset root") from error
        if not target.is_file():
            raise PerformanceEvaluationError("explicit performance image is not a regular file")
        return target, "/".join(relative.parts)
    target = evaluation_input_path(paths, relative)
    if target.is_symlink() or not target.is_file():
        raise PerformanceEvaluationError("explicit performance image is not a regular file")
    return target, _display_path(target, paths.root)


def _digest_tensor(value: torch.Tensor | np.ndarray) -> str:
    array = (value.detach().cpu().contiguous().numpy() if isinstance(value, torch.Tensor)
             else np.ascontiguousarray(value))
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms or not np.isfinite(samples_ms).all():
        raise PerformanceEvaluationError("timing samples must be nonempty and finite")
    return {"mean_ms": float(statistics.mean(samples_ms)),
            "median_ms": float(statistics.median(samples_ms)),
            "p90_ms": float(np.quantile(samples_ms, 0.9)),
            "min_ms": float(min(samples_ms)), "max_ms": float(max(samples_ms))}


def _measure(call: Callable[[], Any], *, device: torch.device,
             method: str) -> tuple[float, Any]:
    if method == "synchronized_cuda_event" and device.type == "cuda":
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        value = call()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end)), value
    start_ns = time.perf_counter_ns()
    value = call()
    return (time.perf_counter_ns() - start_ns) / 1e6, value


def benchmark_feature_pipeline(model: SuperPoint, image: torch.Tensor, *, image_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
                               warmup: int = 5,
                               repeats: int = 30, threshold: float = 0.001,
                               nms_size: int = 8, top_k: int = 1000,
                               model_identity: dict[str, Any] | None = None,
                               compile_model: bool = False, matching_nms_size: int | None = None) -> dict[str, Any]:
    """Measure forward, NMS, sparse sampling and the complete feature path.

    Model forward and sparse sampling use synchronized CUDA events when placed
    on CUDA. NMS and the complete mixed CPU/GPU path use monotonic wall time.
    The function never changes device or silently falls back.
    """
    if not isinstance(model, SuperPoint) or model.detector_only:
        raise PerformanceEvaluationError("performance evaluation requires a descriptor SuperPoint model")
    matching_nms_size = nms_size if matching_nms_size is None else matching_nms_size
    if (type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1
            or type(nms_size) is not int or nms_size < 0 or type(top_k) is not int or top_k < 0
            or type(matching_nms_size) is not int or matching_nms_size < 0
            or type(threshold) not in (int, float) or not math.isfinite(float(threshold))
            or not 0 <= threshold <= 1 or type(compile_model) is not bool):
        raise PerformanceEvaluationError("invalid warmup, repeat, NMS or threshold setting")
    if (image.ndim != 4 or image.shape[:2] != (1, 1) or image.device != next(model.parameters()).device
            or not image.is_floating_point() or image.dtype != next(model.parameters()).dtype
            or not bool(torch.isfinite(image).all())
            or bool((image < 0).any()) or bool((image > 1).any())):
        raise PerformanceEvaluationError("image must be finite [1,1,H,W] in [0,1] on the model device")
    if image_pair is not None:
        for paired in image_pair:
            if (paired.ndim != 4 or paired.shape[:2] != (1, 1) or paired.device != image.device
                    or paired.dtype != image.dtype or not bool(torch.isfinite(paired).all())
                    or bool((paired < 0).any()) or bool((paired > 1).any())):
                raise PerformanceEvaluationError("matching pair images must match image device/dtype and [0,1] BCHW")
    device = image.device
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    height, width = map(int, image.shape[-2:])
    pad_h, pad_w = (-height) % 8, (-width) % 8
    padded = F.pad(image, (0, pad_w, 0, pad_h)).contiguous(
        memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
    was_training = model.training
    model.eval()
    inference_model: torch.nn.Module = model
    compile_first_call_wall_ms = None
    compile_pair_priming_wall_ms = None
    pair_feature_counts = None
    pair_mnn_counts = None

    def forward() -> dict[str, torch.Tensor]:
        return inference_model(padded)

    def nms_from(output: dict[str, torch.Tensor]):
        return ranked_points(output["scores"][0, :height, :width].float(), nms_size=nms_size,
                             threshold=threshold, top_k=top_k)

    def sample_from(output: dict[str, torch.Tensor], points: np.ndarray):
        tensor_points = torch.as_tensor(points, dtype=torch.float32, device=device)
        return sample_descriptors_at_points(output["descriptors_raw"], tensor_points,
                                            (height + pad_h, width + pad_w))

    @torch.inference_mode()
    def extract_match_features(pair_image: torch.Tensor) -> np.ndarray:
        pair_h, pair_w = map(int, pair_image.shape[-2:])
        pair_pad = F.pad(pair_image, (0, (-pair_w) % 8, 0, (-pair_h) % 8))
        output = inference_model(pair_pad.contiguous(memory_format=torch.channels_last
                                  if device.type == "cuda" else torch.contiguous_format))
        pair_points, _ = ranked_points(output["scores"][0, :pair_h, :pair_w].float(),
                                       nms_size=matching_nms_size, threshold=threshold, top_k=top_k)
        point_tensor = torch.as_tensor(pair_points, dtype=torch.float32, device=device)
        descriptors, valid = sample_descriptors_at_points(output["descriptors_raw"], point_tensor,
                                                           (pair_h + (-pair_h) % 8,
                                                            pair_w + (-pair_w) % 8))
        return descriptors[valid].detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.inference_mode()
    def full_extract():
        output = forward()
        points, scores = nms_from(output)
        descriptors, valid = sample_from(output, points)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return output, points, scores, descriptors, valid

    try:
        if compile_model:
            if not hasattr(torch, "compile"):
                raise PerformanceEvaluationError("this PyTorch build does not provide torch.compile")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compile_start_ns = time.perf_counter_ns()
            inference_model = torch.compile(model)
            with torch.inference_mode():
                forward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compile_first_call_wall_ms = (time.perf_counter_ns() - compile_start_ns) / 1e6
            if image_pair is not None:
                # Both shapes must be compiled before the steady-state memory reset.
                prime_start_ns = time.perf_counter_ns()
                mutual_nearest_matches(*(extract_match_features(view) for view in image_pair))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                compile_pair_priming_wall_ms = (time.perf_counter_ns() - prime_start_ns) / 1e6
        for _ in range(warmup):
            full_extract()
            if image_pair is not None:
                mutual_nearest_matches(*(extract_match_features(view) for view in image_pair))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        timings: dict[str, list[float]] = {name: [] for name in
            ("model_forward", "nms", "sparse_descriptor_sampling", "feature_extraction",
             "matching", "matching_inclusive_pair")}
        methods = {"model_forward": "synchronized_cuda_event" if device.type == "cuda" else "cpu_wall_clock",
                   "nms": "cpu_wall_clock",
                   "sparse_descriptor_sampling": "synchronized_cuda_event" if device.type == "cuda" else "cpu_wall_clock",
                   "feature_extraction": "cpu_wall_clock",
                   "matching": "cpu_wall_clock",
                   "matching_inclusive_pair": ("cpu_wall_clock" if device.type == "cpu"
                                               else "cpu_wall_clock_with_cuda_synchronization")}
        last_forward = None
        last_points = last_scores = last_descriptors = last_valid = None
        with torch.inference_mode():
            for _ in range(repeats):
                elapsed, output = _measure(forward, device=device, method=methods["model_forward"])
                timings["model_forward"].append(elapsed)
                last_forward = output
                elapsed, pair = _measure(lambda: nms_from(output), device=device, method=methods["nms"])
                timings["nms"].append(elapsed)
                points, scores = pair
                elapsed, sampled = _measure(lambda: sample_from(output, points), device=device,
                                            method=methods["sparse_descriptor_sampling"])
                timings["sparse_descriptor_sampling"].append(elapsed)
                descriptors, valid = sampled
                elapsed, complete = _measure(full_extract, device=device,
                                             method=methods["feature_extraction"])
                timings["feature_extraction"].append(elapsed)
                last_points, last_scores, last_descriptors, last_valid = points, scores, descriptors, valid
                # Keep the full path output from the same final repetition for hashes.
                last_forward = complete[0]
            if image_pair is not None:
                pair_descriptors = (extract_match_features(image_pair[0]),
                                    extract_match_features(image_pair[1]))
                pair_feature_counts = [int(len(pair_descriptors[0])), int(len(pair_descriptors[1]))]
                for _ in range(repeats):
                    elapsed, matched = _measure(
                        lambda: mutual_nearest_matches(*pair_descriptors), device=device,
                        method="cpu_wall_clock")
                    timings["matching"].append(elapsed)
                    pair_mnn_counts = int(len(matched[0]))

                    def end_to_end_pair():
                        descriptors0 = extract_match_features(image_pair[0])
                        descriptors1 = extract_match_features(image_pair[1])
                        value = mutual_nearest_matches(descriptors0, descriptors1)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        return value

                    elapsed, _ = _measure(end_to_end_pair, device=device, method="cpu_wall_clock")
                    timings["matching_inclusive_pair"].append(elapsed)
    finally:
        model.train(was_training)

    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        memory = {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                  "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}
    assert last_forward is not None and last_points is not None and last_scores is not None
    assert last_descriptors is not None and last_valid is not None
    return {"schema": "superpoint_performance_measurement_v2", "status": "COMPLETED",
        "starts_with": "decoded resized device tensors; excludes file I/O and initial upload",
        "measurement_scope": ("paired SuperPoint extraction + CPU MNN" if image_pair is not None
                               else "single-image SuperPoint feature extraction"),
        "protocol_id": "performance_feature_path_and_matching_v2",
        "device": str(device), "batch_size": 1, "timing_methods": methods,
        "precision": str(next(model.parameters()).dtype), "torch_compile": compile_model,
        "compile_profile": {"status": "MEASURED" if compile_model else "NOT_REQUESTED",
            "enabled": compile_model,
            "first_call_wall_ms": compile_first_call_wall_ms,
            "pair_priming_wall_ms": compile_pair_priming_wall_ms,
            "first_call_scope": ("torch.compile first invocation plus first forward"
                                 if compile_model else None),
            "steady_state_model_forward": (_summary(timings["model_forward"])
                                           if compile_model else None),
            "steady_state_matching_inclusive_pair": (
                _summary(timings["matching_inclusive_pair"])
                if compile_model and image_pair is not None else None)},
        "warmup": warmup, "repeats": repeats, "input_hw": [height, width],
        "matching_pair_hw": ([list(map(int, image_pair[0].shape[-2:])),
                               list(map(int, image_pair[1].shape[-2:]))]
                              if image_pair is not None else None),
        "padded_hw": [height + pad_h, width + pad_w], "nms_size": nms_size,
        "matching_nms_size": matching_nms_size,
        "threshold_inclusive": float(threshold), "top_k": top_k,
        "model_identity": model_identity or {"kind": "unregistered_fixture_model"},
        "measurements": {key: (_summary(value) if value else None) for key, value in timings.items()},
        "memory": memory, "result_identity": {"keypoint_count": int(len(last_points)),
            "valid_descriptor_count": int(last_valid.sum().item()),
            "scores_sha256": _digest_tensor(last_scores),
            "descriptors_sha256": _digest_tensor(last_descriptors),
            "dense_score_sha256": _digest_tensor(last_forward["scores"][0, :height, :width].float()),
            "matching_input_keypoint_counts": pair_feature_counts,
            "mnn_match_count": pair_mnn_counts},
        "memory_measurement_scope": ("post-warmup steady-state; compile startup allocations excluded"
                                     if compile_model else "post-warmup measurement interval"),
        "environment": _environment(device)}


def _configure_formal_performance():
    """Apply the Phase 21.1 process settings before decoding or inference."""
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as error:
            raise PerformanceEvaluationError(
                "formal performance must start in a fresh process to set one PyTorch inter-op thread"
            ) from error
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _benchmark_formal_performance(model, image, image_pair, identity, compile_model):
    """Replay the Phase 21.1 measurement order with separate memory intervals."""
    settings = dict(warmup=8, repeats=30, threshold=0.001, top_k=1000,
                    model_identity=identity, compile_model=compile_model)
    detector = benchmark_feature_pipeline(model, image, nms_size=4, **settings)
    paired = benchmark_feature_pipeline(model, image, image_pair=image_pair, nms_size=8, **settings)
    return {
        "schema": FORMAL_PERFORMANCE_SCHEMA, "status": "COMPLETED",
        "protocol_id": FORMAL_PERFORMANCE_PROTOCOL_ID,
        "device": detector["device"], "precision": detector["precision"],
        "torch_compile": compile_model, "input_hw": detector["input_hw"],
        "warmup": 8, "repeats": 30, "nms_size": 4, "matching_nms_size": 8,
        "top_k": 1000, "threshold_inclusive": 0.001, "model_identity": identity,
        "environment": paired["environment"],
        "compile_cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "compile_note": ("Detector first call includes compilation or cache lookup. "
                         "The subsequent paired call can reuse the same compiler cache."),
        "detector_nms4": detector, "matching_nms8": paired,
    }


def run_performance_evaluation(paths: RepositoryPaths | str | Path, *, checkpoint_path: str | None,
                               image_path: str | None, output_path: str, match_image_path: str | None = None,
                               fixture: bool = False,
                               device_name: str = "cpu", dtype_name: str = "float32",
                               warmup: int = 5, repeats: int = 30,
                               nms_size: int = 8, top_k: int = 1000,
                               threshold: float = 0.001, compile_model: bool = False, image_hw=None,
                               matching_nms_size: int | None = None, formal: bool = False,
                               progress=None) -> dict[str, Any]:
    """Load an explicit model/image or a quarantined CPU fixture and write a run artifact."""
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    matching_nms_size = nms_size if matching_nms_size is None else matching_nms_size
    if formal:
        if (fixture or device_name != "cuda:0" or dtype_name not in ("float32", "float16")
                or tuple(image_hw or ()) not in ((240, 320), (480, 640), (720, 1280))
                or (warmup, repeats, nms_size, matching_nms_size, top_k, threshold) != (8, 30, 4, 8, 1000, 0.001)
                or match_image_path is None):
            raise PerformanceEvaluationError("formal performance requires the frozen size, CUDA, paired images and timing settings")
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090":
            raise PerformanceEvaluationError("formal performance requires the RTX 4090")
    target = paths.artifact_path(output_path)
    manifest_target = target.with_name(target.name + ".manifest.json")
    if target.exists() or target.is_symlink() or manifest_target.exists() or manifest_target.is_symlink():
        raise FileExistsError(target)
    if fixture:
        if (checkpoint_path is not None or image_path is not None or device_name != "cpu"
                or dtype_name != "float32"):
            raise PerformanceEvaluationError("fixture mode uses an internal synthetic float32 image and CPU only")
        from .model import SuperPoint
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = SuperPoint(channels=(4, 4, 8, 8, 8)).cpu().eval()
        yy, xx = torch.meshgrid(torch.arange(96), torch.arange(128), indexing="ij")
        image = (((xx * 3 + yy * 7 + (xx * yy) % 17) % 255).float() / 254)[None, None]
        image2 = (((xx * 5 + yy * 11 + (xx * yy) % 23) % 255).float() / 254)[None, None]
        image_pair = (image, image2)
        model_identity = {"kind": "random_cpu_fixture", "seed": 19,
                          "model_config": {"channels": list(model.channels),
                                           "descriptor_dim": model.descriptor_dim}}
    else:
        if checkpoint_path is None or image_path is None:
            raise PerformanceEvaluationError("non-fixture mode requires explicit checkpoint and image paths")
        checkpoint = evaluation_input_path(paths, checkpoint_path)
        image_file, image_identity_path = _resolve_image_path(paths, image_path)
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise PerformanceEvaluationError("checkpoint must be an explicit regular file")
        dtype_options = {"float32": torch.float32, "float16": torch.float16}
        if dtype_name not in dtype_options:
            raise PerformanceEvaluationError("dtype must be float32 or float16")
        requested_device = torch.device(device_name)
        if requested_device.type == "cpu" and dtype_name != "float32":
            raise PerformanceEvaluationError("CPU performance timing supports float32 only")
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            raise PerformanceEvaluationError("CUDA was requested but is unavailable; CPU fallback is disabled")
        model_sha = sha256_file(checkpoint)
        if formal:
            image2_file, _ = _resolve_image_path(paths, match_image_path)
            if (model_sha != FORMAL_PERFORMANCE_CHECKPOINT_SHA256
                    or (sha256_file(image_file), sha256_file(image2_file)) != FORMAL_PERFORMANCE_IMAGE_SHA256):
                raise PerformanceEvaluationError("formal performance checkpoint or image hashes differ from the frozen inputs")
        if formal:
            _configure_formal_performance()
        model = load_weights(checkpoint, device=requested_device, expected_model_type="superpoint")
        model = model.to(dtype=dtype_options[dtype_name])
        gray, resized = _read_performance_image(image_file, image_hw)
        image = torch.from_numpy(resized.copy()).to(
            device=requested_device, dtype=dtype_options[dtype_name])[None, None] / 255.0
        image_pair = None
        if match_image_path is not None:
            image2_file, image2_identity_path = _resolve_image_path(paths, match_image_path)
            _, resized2 = _read_performance_image(image2_file, image_hw)
            image2 = torch.from_numpy(resized2.copy()).to(
                device=requested_device, dtype=dtype_options[dtype_name])[None, None] / 255.0
            image_pair = (image, image2)
        model_identity = {"checkpoint_path": _display_path(checkpoint, paths.root),
            "checkpoint_sha256": model_sha, "image_path": image_identity_path,
            "image_sha256": sha256_file(image_file), "image_hw": list(gray.shape),
            "match_image_path": image2_identity_path if match_image_path is not None else None,
            "match_image_sha256": sha256_file(image2_file) if match_image_path is not None else None}
    if progress is not None:
        progress.note("Performance benchmark starting: model execution, warmup and timed repeats")
    if formal:
        report = _benchmark_formal_performance(model, image, image_pair, model_identity, compile_model)
    else:
        report = benchmark_feature_pipeline(model, image, image_pair=image_pair, warmup=warmup, repeats=repeats,
            threshold=threshold, nms_size=nms_size, top_k=top_k, model_identity=model_identity,
            compile_model=compile_model, matching_nms_size=matching_nms_size)
    if progress is not None:
        progress.note("Performance benchmark timings complete; writing result artifact")
    report.update({"source_sha256": sha256_file(Path(__file__)),
                   "source_tree_sha256": source_tree_sha256(),
                   "git": git_state(paths.root), "fixture_only": bool(fixture),
                   "formal_performance_claim": bool(formal)})
    parent_relative = (target.parent.relative_to(paths.root) if target.is_relative_to(paths.root)
                       else target.parent)
    if parent_relative.parts:
        paths.ensure_internal_dir(parent_relative)
    encoded = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False,
                         allow_nan=False).encode("utf-8") + b"\n"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, target)
    except FileExistsError:
        raise FileExistsError(target)
    finally:
        temporary.unlink(missing_ok=True)
    report_sha = sha256_file(target)
    manifest = {"schema": "superpoint_performance_run_manifest_v2", "status": "COMPLETED",
        "completion": True, "run_id": target.stem, "mode": "formal" if formal else "fixture" if fixture else "custom",
        "protocol_id": report["protocol_id"], "fixture_only": bool(fixture),
        "resolved_config": {"device": device_name, "dtype": dtype_name, "warmup": warmup,
            "repeats": repeats, "nms_size": nms_size, "matching_nms_size": matching_nms_size, "top_k": top_k,
            "threshold_inclusive": threshold, "compile_model": compile_model, "image_hw": list(image_hw) if image_hw else None},
        "source_sha256": report["source_sha256"], "source_tree_sha256": report["source_tree_sha256"],
        "input_identity": report["model_identity"],
        "output": {"path": _display_path(target, paths.root), "sha256": report_sha},
        "environment": report["environment"], "optimizer_updates": 0}
    manifest["resolved_config_sha256"] = canonical_sha256(manifest["resolved_config"])
    manifest_bytes = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False,
                                allow_nan=False).encode("utf-8") + b"\n"
    with manifest_target.open("xb") as stream:
        stream.write(manifest_bytes); stream.flush(); os.fsync(stream.fileno())
    verification = verify_performance_artifact(paths, output_path)
    return {"status": "COMPLETED", "fixture_only": bool(fixture),
            "artifact_path": _display_path(target, paths.root),
            "artifact_sha256": report_sha,
            "manifest_path": _display_path(manifest_target, paths.root),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "artifact_verification": verification, "report": report}
