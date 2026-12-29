"""Protocol-bound detector, HPatches, pose, and Top-K evaluation runners.

The runners keep the historical HPatches sampler, COLMAP and ScanNet camera
conventions, and fixed pair order at the dataset boundary. Formal, custom, and
CPU-fixture modes share the same measurement functions. No cache is reused.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .evaluation import (EvaluationError, HPATCHES_CACHE_PROTOCOL_ID,
    HPATCHES_PRIMARY_PROTOCOL_ID, MULTI_TOPK_PROTOCOL_ID, POSE_PROTOCOL_ID,
    canonical_sha256, countmatched_threshold, directional_repeatability, estimate_pose_v3,
    keypoints_to_normalized, mask_points, mutual_nearest_matches,
    official_pose_auc, paired_pose_auc_bootstrap, pool_direction_rows, project_xy,
    ranked_points, raw_score_map, paired_repeatability,
    resize_gray_long_edge, resize_intrinsics_colmap, resize_intrinsics_scannet,
    sample_hpatches_legacy_descriptors, sha256_file)
from .evaluation_datasets import (coco_trajectory, hpatches_pairs, megadepth_pairs,
                                 scannet_pairs, shapes_native120)
from .evaluation_paths import evaluation_input_path
from .geometry import tf1_bilinear_center_crop, warp_image, valid_mask
from .inference import sample_descriptors_at_points
from .model import MagicPoint, SuperPoint
from .paths import RepositoryPaths, validate_id
from .training.provenance import git_state, source_tree_sha256
from .weights import load_weights
from .cli_progress import progress_iter


TOP_K_VALUES = (100, 300, 500, 1000, 2000)
POSE_RANSAC_BASE_SEED = 1739
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0
HPATCHES_BASE_SEED = 1


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            raise EvaluationError("NaN cannot be written into an evaluation artifact")
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported evaluation artifact value: {type(value).__name__}")


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(_safe_json(payload), sort_keys=True, indent=2,
                         ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    with path.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(encoded).hexdigest()


def _write_jsonl_exclusive(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for row in rows:
            data = json.dumps(_safe_json(row), sort_keys=True, ensure_ascii=False,
                              allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
            stream.write(data)
            digest.update(data)
        stream.flush()
        os.fsync(stream.fileno())
    return digest.hexdigest()


def _pair_row_inventory(pairs, k_values, *, depth=False):
    identity_fields = ("pair_id", "image0_sha256", "image1_sha256")
    identity_fields += ("sequence", "image") if pairs and "sequence" in pairs[0] else ("scene_id",)
    rows = [{**{key: pair[key] for key in identity_fields}, "top_k": k,
             **({"metric_family": "pose"} if depth else {})}
            for k in k_values for pair in pairs]
    if depth:
        rows.extend({**{key: pair[key] for key in identity_fields}, "top_k": k,
                     "metric_family": "depth"} for k in k_values for pair in pairs)
    return rows


def _check_count_chain(row, *fields):
    values = [row.get(field) for field in fields]
    if any(type(value) is not int or value < 0 for value in values) or values != sorted(values):
        raise EvaluationError(f"invalid metric numerators/denominators: {', '.join(fields)}")
    return values


def _validate_metric_rows(rows, expected, domain, config, summary):
    if len(rows) != len(expected) or any(
            any(key not in row or row[key] != value for key, value in identity.items())
            for row, identity in zip(rows, expected)):
        raise EvaluationError("evaluation rows differ from ordered input IDs, types or K")
    if domain == "hpatches" and any("exact_3_5" in row for row in rows):
        if not all("exact_3_5" in row for row in rows) or "exact_3_5_per_k" not in summary:
            raise EvaluationError("incomplete HPatches Exact 3.5 results")
        _validate_metric_rows([row["exact_3_5"] for row in rows], expected, domain, config,
            {"protocol_mode": summary["protocol_mode"], "per_k": summary["exact_3_5_per_k"]})
    for row in rows:
        if domain == "hpatches":
            _, _, _, mnn, denominator = _check_count_chain(
                row, "correct_mnn_1", "correct_mnn_3", "correct_mnn_5", "mnn_count",
                "matching_score_denominator")
            if denominator != min(row["candidate_count0"], row["candidate_count1"]):
                raise EvaluationError("HPatches matching score denominator differs from selected counts")
            for radius in (1, 3, 5):
                good = row[f"correct_mnn_{radius}"]
                if (row.get(f"precision_{radius}") != (good / mnn if mnn else 0.0)
                        or row.get(f"matching_score_{radius}") != (good / denominator if denominator else 0.0)):
                    raise EvaluationError("HPatches ratios differ from raw counts")
            _check_count_chain(row, "repeated_queries", "eligible_queries")
        elif domain in {"megadepth1500", "scannet1500"}:
            if row.get("metric_family") == "depth":
                for direction in ("forward", "reverse"):
                    result = row[direction]
                    *_, visible, total = _check_count_chain(result, "correct1", "correct3",
                                                             "correct5", "evaluable_visible", "total_mnn")
                    status = result["status_counts"]
                    if status.get("0") != visible or sum(status.values()) != total:
                        raise EvaluationError("ScanNet depth status counts do not reconcile")
                _, both = _check_count_chain(row["bidirectional"], "correct3", "evaluable_visible")
                if both > min(row["forward"]["evaluable_visible"], row["reverse"]["evaluable_visible"]):
                    raise EvaluationError("ScanNet bidirectional count exceeds directional counts")
            else:
                *_, matches = _check_count_chain(row, "recover_pose_cheirality_support",
                                                "essential_ransac_support", "mnn_count")
                if matches > min(row["selected_points0"], row["selected_points1"]):
                    raise EvaluationError("Pose MNN count exceeds selected points")
                if row.get("pose_auc_success") is True:
                    values = [row.get(k) for k in ("rotation_error_deg", "translation_error_deg", "pose_error_deg")]
                    if (any(type(v) not in (float, int) or not 0 <= v <= 180 for v in values)
                            or values[2] != max(values[:2]) or row.get("pose_success") is not True):
                        raise EvaluationError("Pose AUC success lacks consistent finite errors")
                elif row.get("pose_auc_success") is not False or row.get("pose_error_deg") != "Infinity":
                    raise EvaluationError("Pose failure must contribute positive infinity")
        elif domain == "detector":
            family = row.get("family")
            if family == "natural_edge":
                _check_count_chain(row, "edge8_numerator", "edge8_denominator")
            elif family == "artificial_boundary":
                _check_count_chain(row, "artifact_detections", "detections")
                _check_count_chain(row, "boundary_artifact_detections", "detections")
            elif family == "trajectory":
                expected_values = {"k": config["fixed_point_counts"], "cm": config["countmatched_targets"]}
                for profile in ("native", "ha100"):
                    for operating_point, values in expected_values.items():
                        direction_sets = row[f"{profile}_repeatability_by_{operating_point}"]
                        if set(direction_sets) != {str(value) for value in values}:
                            raise EvaluationError("COCO detector operating-point inventory is invalid")
                        for directions in direction_sets.values():
                            if set(directions) != {"clean_to_warp", "warp_to_clean"}:
                                raise EvaluationError("COCO detector directions are missing")
                            for direction in directions.values():
                                _check_count_chain(direction, "matched_1", "matched_3",
                                                   "error_count_le5", "eligible")
            else:
                _check_count_chain(row, "true_positive", "detected")
                _check_count_chain(row, "true_positive", "ground_truth")
                if (row["precision_denominator"] != row["detected"]
                        or row["recall_denominator"] != row["ground_truth"]
                        or row["precision_numerator"] != row["true_positive"]
                        or row["recall_numerator"] != row["true_positive"]):
                    raise EvaluationError("Shapes detector denominators differ from raw counts")
    if domain == "detector" and config.get("split") == "native120":
        if summary.get("frozen_native120") != _shapes_native120_summary(rows):
            raise EvaluationError("Shapes native120 AP/recall differs from recomputed rows")
    if domain in {"hpatches", "megadepth1500", "scannet1500"}:
        k_values = config.get("matching_top_k", config.get("top_k"))
        if set(summary.get("per_k", {})) != {str(k) for k in k_values}:
            raise EvaluationError("evaluation summary K inventory differs from configuration")
        for k in k_values:
            subset = [row for row in rows if row["top_k"] == k and row.get("metric_family") != "depth"]
            aggregate = (_aggregate_hpatches(subset, mode=summary["protocol_mode"])
                         if domain == "hpatches" else _aggregate_pose(subset))
            if summary["per_k"][str(k)] != _safe_json(aggregate):
                raise EvaluationError("evaluation summary differs from recomputed rows")


def verify_evaluation_run(paths: RepositoryPaths | str | Path, *, domain: str,
                         run_id: str, progress=None) -> dict[str, Any]:
    """Reopen a completed run and verify its immutable start and output identities."""
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    relative = Path("runs") / "evaluations" / domain / validate_id(run_id, label="evaluation run ID")
    root = paths.artifact_path(relative)
    if root.is_symlink() or not root.is_dir():
        raise EvaluationError("evaluation run directory is missing or unsafe")
    start_path, completion_path = root / "run_manifest.json", root / "completion.json"
    if (start_path.is_symlink() or completion_path.is_symlink()
            or not start_path.is_file() or not completion_path.is_file()):
        raise EvaluationError("evaluation run start or completion manifest is missing")
    try:
        start = json.loads(start_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError("evaluation run manifest is unreadable") from error
    if (not isinstance(start, dict) or not isinstance(completion, dict)
            or start.get("schema") != "superpoint_evaluation_run_manifest_v2"
            or start.get("status") != "RUNNING" or start.get("completion") is not False
            or start.get("domain") != domain or start.get("run_id") != run_id
            or completion.get("status") != "COMPLETED" or completion.get("completion") is not True
            or any(completion.get(key) != value for key, value in start.items()
                   if key not in {"status", "completion"})
            or completion.get("start_manifest_sha256") != sha256_file(start_path)
            or start.get("resolved_config_sha256") != canonical_sha256(start.get("resolved_config"))
            or (root / "failure.json").exists()):
        raise EvaluationError("evaluation completion identity does not match its immutable run start")
    checkpoint = start.get("checkpoint")
    if checkpoint and "path" in checkpoint:
        target = evaluation_input_path(paths, checkpoint["path"])
        if target.is_symlink() or not target.is_file() or sha256_file(target) != checkpoint["sha256"]:
            raise EvaluationError("evaluation checkpoint bytes differ from the run identity")
    outputs = completion.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {"per_image_or_pair.jsonl", "summary.json"}:
        raise EvaluationError("evaluation completion output inventory is invalid")
    for name, record in outputs.items():
        target = root / name
        if (not isinstance(record, dict) or target.is_symlink() or not target.is_file()
                or sha256_file(target) != record.get("sha256")):
            raise EvaluationError(f"evaluation output is missing or changed: {name}")
    if domain == "detector" and "progress_sha256" in completion:
        progress_log = root / "progress.jsonl"
        if (progress_log.is_symlink() or not progress_log.is_file()
                or sha256_file(progress_log) != completion["progress_sha256"]):
            raise EvaluationError("detector progress log is missing or changed")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise EvaluationError("evaluation summary must be a JSON object")
    rows = []
    with (root / "per_image_or_pair.jsonl").open(encoding="utf-8") as stream:
        for line in progress_iter(stream, progress, f"Verifying evaluation run {run_id}", completion.get("row_count")):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationError("evaluation row file contains invalid JSON") from error
            if not isinstance(row, dict):
                raise EvaluationError("evaluation row must be a JSON object")
            rows.append(row)
    row_count = len(rows)
    if (row_count != completion.get("row_count")
            or row_count != outputs["per_image_or_pair.jsonl"].get("rows")):
        raise EvaluationError("evaluation row count differs from completion manifest")
    _validate_metric_rows(rows, start["expected_rows"], domain, start["resolved_config"], summary)
    return {"status": "VERIFIED", "run_id": run_id, "domain": domain,
            "mode": completion["mode"], "protocol_id": completion["protocol_id"],
            "rows": row_count, "outputs": outputs,
            "fixture_only": completion["mode"] == "fixture"}


def compare_evaluation_runs(paths: RepositoryPaths, *, domain: str, baseline_id: str,
                            candidate_id: str, progress=None) -> dict[str, Any]:
    """Compute paired model deltas from two verified runs sharing one identity."""
    if domain not in {"hpatches", "megadepth1500", "scannet1500"} or baseline_id == candidate_id:
        raise EvaluationError("paired comparison requires distinct benchmark runs")
    run_ids = (baseline_id, candidate_id)
    verified = [verify_evaluation_run(paths, domain=domain, run_id=run_id, progress=progress)
                for run_id in progress_iter(run_ids, progress, "Verifying comparison runs", len(run_ids))]
    roots = [paths.artifact_path(f"runs/evaluations/{domain}/{result['run_id']}")
             for result in verified]
    starts = [json.loads((root / "run_manifest.json").read_text(encoding="utf-8")) for root in roots]
    baseline, candidate = starts
    if any(baseline[key] != candidate[key] for key in (
            "mode", "protocol_id", "resolved_config_sha256", "dataset", "expected_rows", "source_tree_sha256")):
        raise EvaluationError("paired comparison requires matching protocol, source and ordered dataset identity")
    tables = [[json.loads(line) for line in (root / "per_image_or_pair.jsonl").read_text().splitlines()]
              for root in roots]
    comparisons = {}
    k_values = sorted({row["top_k"] for row in tables[0]})
    for k in progress_iter(k_values, progress, "Computing paired evaluation intervals", len(k_values)):
        a, b = ([row for row in rows if row["top_k"] == k and row.get("metric_family") != "depth"]
                for rows in tables)
        if domain == "hpatches":
            if len({row["sequence"] for row in a}) < 2:
                raise EvaluationError("paired interval requires at least two HPatches sequences")
            comparisons[str(k)] = {field: _bootstrap_hpatches_metric(
                a, b, key=field, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
                for field in ("precision_3", "matching_score_3", "repeatability", "correct_3")}
            if all("exact_3_5" in row for row in [*a, *b]):
                comparisons[str(k)]["exact_3_5"] = {field: _bootstrap_hpatches_metric(
                    [row["exact_3_5"] for row in a], [row["exact_3_5"] for row in b],
                    key=field, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
                    for field in ("precision_3", "matching_score_3", "repeatability", "correct_3")}
        else:
            groups = {row["pair_id"]: (str(row["pair_id"]) if domain == "megadepth1500" else row["scene_id"])
                      for row in a}
            if len(set(groups.values())) < 2:
                raise EvaluationError("paired interval requires at least two resampling groups")
            comparisons[str(k)] = paired_pose_auc_bootstrap(
                {row["pair_id"]: float(row["pose_error_deg"]) for row in b},
                {row["pair_id"]: float(row["pose_error_deg"]) for row in a}, groups,
                replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    return {"schema": "superpoint_paired_model_comparison_v1", "status": "COMPLETED",
            "direction": "candidate minus baseline", "domain": domain, "mode": baseline["mode"],
            "protocol_id": baseline["protocol_id"], "runs": verified,
            "bootstrap_unit": {"hpatches": "sequence", "megadepth1500": "pair_id",
                               "scannet1500": "scene_id"}[domain],
            "equivalence_claim": False, "unseen_scene_generalization_claim": False,
            "per_k": comparisons}


class _EvaluationRun:
    def __init__(self, paths: RepositoryPaths, domain: str, run_id: str,
                 config: dict[str, Any], checkpoint: dict[str, Any], dataset: dict[str, Any], *,
                 expected_rows: list[dict[str, Any]]):
        self.paths = paths
        self.run_id = validate_id(run_id, label="evaluation run ID")
        self.relative = Path("runs") / "evaluations" / domain / self.run_id
        target = paths.artifact_path(self.relative)
        state = git_state(paths.root)
        paths.ensure_internal_dir(self.relative.parent)
        target.mkdir()
        self.root = target
        self.started = time.monotonic()
        self.config = config
        self.dataset = dataset
        self.checkpoint = checkpoint
        self.source_files = {
            "evaluation_runners.py": sha256_file(Path(__file__)),
            "evaluation_datasets.py": sha256_file(Path(__file__).with_name("evaluation_datasets.py")),
        }
        self.manifest = {
            "schema": "superpoint_evaluation_run_manifest_v2", "status": "RUNNING",
            "completion": False, "run_id": self.run_id, "domain": domain,
            "mode": config["mode"], "protocol_id": config["protocol_id"],
            "resolved_config": config, "resolved_config_sha256": canonical_sha256(config),
            "checkpoint": checkpoint, "dataset": dataset, "expected_rows": expected_rows,
            "source_files_sha256": self.source_files,
            "source_tree_sha256": source_tree_sha256(), "git": state,
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "opencv": cv2.__version__,
                "cuda_available": bool(torch.cuda.is_available()), "device": config["device"],
                "optimizer_updates": 0},
            "cache_policy": "none; no cached feature/result reuse",
        }
        self.manifest_path = self.root / "run_manifest.json"
        self.start_sha256 = _write_json_exclusive(self.manifest_path, self.manifest)

    def finish(self, rows: list[dict[str, Any]], summary: dict[str, Any],
               extra: dict[str, Any] | None = None, *, progress=None):
        if progress is not None:
            progress.note(f"Validating and saving evaluation results | Output: {self.root}")
        _validate_metric_rows(_safe_json(rows), self.manifest["expected_rows"], self.manifest["domain"],
                              self.config, _safe_json(summary))
        if (self.config["mode"] == "formal"
                and source_tree_sha256() != self.manifest["source_tree_sha256"]):
            raise EvaluationError("formal evaluation source changed while running")
        rows_path, summary_path = self.root / "per_image_or_pair.jsonl", self.root / "summary.json"
        row_sha = _write_jsonl_exclusive(rows_path, rows)
        summary_sha = _write_json_exclusive(summary_path, summary)
        self.manifest.update({"status": "COMPLETED", "completion": True,
            "row_count": len(rows), "start_manifest_sha256": self.start_sha256, "outputs": {
                "per_image_or_pair.jsonl": {"sha256": row_sha, "rows": len(rows)},
                "summary.json": {"sha256": summary_sha}},
            "wall_seconds": time.monotonic() - self.started})
        if extra:
            self.manifest.update(extra)
        # The initial RUNNING manifest is the immutable run start. Completion
        # metadata is a separate file; readers can detect interrupted runs.
        _write_json_exclusive(self.root / "completion.json", self.manifest)
        self.manifest["artifact_verification"] = verify_evaluation_run(
            self.paths, domain=self.manifest["domain"], run_id=self.run_id, progress=progress)
        if progress is not None:
            progress.note(f"Evaluation artifacts verified: {len(rows):,} rows | Output: {self.root}")
        return self.manifest

    def fail(self, error: BaseException) -> None:
        failure = {"schema": "superpoint_evaluation_failure_v1", "status": "FAILED",
                   "completion": False, "run_id": self.run_id,
                   "error_type": type(error).__name__, "message": str(error),
                   "wall_seconds": time.monotonic() - self.started}
        _write_json_exclusive(self.root / "failure.json", failure)


def _execution_mode(mode: str, limit: int | None, device: str) -> None:
    if mode not in ("formal", "custom", "fixture"):
        raise EvaluationError("mode must be formal, custom, or fixture")
    if mode == "formal" and limit is not None:
        raise EvaluationError("formal evaluation does not accept a pair/image limit")
    if mode == "fixture" and (limit is None or not 1 <= limit <= 2 or device != "cpu"):
        raise EvaluationError("fixture mode requires limit 1 or 2 and CPU")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise EvaluationError("limit must be a positive integer")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise EvaluationError("CUDA requested but unavailable; CPU fallback is disabled")


def _load_eval_model(paths: RepositoryPaths, checkpoint_path: str, device: str,
                     *, descriptors: bool = False) -> tuple[SuperPoint, dict[str, Any]]:
    if torch.is_autocast_enabled(torch.device(device).type):
        raise EvaluationError("this evaluation protocol requires autocast to be disabled")
    target = evaluation_input_path(paths, checkpoint_path)
    if target.is_symlink() or not target.is_file():
        raise EvaluationError("checkpoint must be a regular file")
    digest = sha256_file(target)
    try:
        model = load_weights(target, device=device)
    except (OSError, RuntimeError, ValueError) as error:
        raise EvaluationError("checkpoint is not a supported safe public weight-only artifact") from error
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise EvaluationError("this evaluation protocol requires FP32 model weights")
    if descriptors and (not isinstance(model, SuperPoint) or model.detector_only):
        raise EvaluationError("this protocol requires a descriptor SuperPoint checkpoint")
    return model.eval(), {"path": checkpoint_path, "sha256": digest,
                          "model_type": "magicpoint" if model.detector_only else "superpoint",
                          "model_config": model.get_config()}


@torch.inference_mode()
def _features(model: SuperPoint, gray_u8: np.ndarray, *, nms_size: int,
              threshold: float, top_k: int, descriptor_profile: str = "exact",
              positive_only: bool = False, also_exact: bool = False) -> dict[str, Any]:
    value = np.asarray(gray_u8)
    if (value.ndim != 2 or value.dtype not in (np.uint8, np.float32)
            or (value.dtype == np.float32 and
                (not np.isfinite(value).all() or value.min(initial=0) < 0 or value.max(initial=1) > 1))):
        raise EvaluationError("model image input must be grayscale uint8 or normalized float32")
    height, width = map(int, value.shape)
    image = torch.from_numpy(value.copy()).to(next(model.parameters()).device, dtype=torch.float32)
    if value.dtype == np.uint8:
        image = image / 255.0
    image = image[None, None]
    padded = F.pad(image, (0, (-width) % 8, 0, (-height) % 8))
    raw = model(padded.contiguous(memory_format=torch.channels_last
                                 if padded.device.type == "cuda" else torch.contiguous_format))
    score_map = raw["scores"][0, :height, :width].float()
    if positive_only:
        score_map = torch.where(score_map > 0, score_map, torch.full_like(score_map, -1.0))
    points, scores = ranked_points(score_map,
                                   nms_size=nms_size, threshold=threshold, top_k=top_k)
    desc = None
    exact_desc = None
    valid_count = None
    if not model.detector_only and descriptor_profile != "none":
        point_tensor = torch.as_tensor(points, dtype=torch.float32, device=padded.device)
        if descriptor_profile == "hpatches_legacy_global_v2":
            desc_t = sample_hpatches_legacy_descriptors(raw["descriptors_raw"], point_tensor)
            valid = torch.ones(len(points), dtype=torch.bool, device=padded.device)
        elif descriptor_profile == "exact_pixel_center_v3":
            desc_t, valid = sample_descriptors_at_points(raw["descriptors_raw"], point_tensor,
                (height + (-height) % 8, width + (-width) % 8))
        elif descriptor_profile == "none":
            desc_t = None
        else:
            raise EvaluationError(f"unknown descriptor profile: {descriptor_profile}")
        if also_exact:
            exact, _ = sample_descriptors_at_points(raw["descriptors_raw"], point_tensor,
                (height + (-height) % 8, width + (-width) % 8))
            exact_desc = exact.detach().cpu().numpy().astype(np.float32)
        if desc_t is not None:
            desc, valid_count = desc_t.detach().cpu().numpy().astype(np.float32), int(valid.sum().item())
    return {"keypoints": points.astype(np.float64), "scores": scores.astype(np.float32),
            "descriptors": desc, "descriptors_exact": exact_desc, "valid_descriptor_count": valid_count,
            "image_hw": [height, width],
            "score_sha256": hashlib.sha256(raw["scores"][0, :height, :width].float().cpu().numpy().astype("<f4").tobytes()).hexdigest()}


def _hpatches_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.dtype != np.uint8 or image.ndim != 3:
        raise EvaluationError(f"could not decode HPatches color image: {path.name}")
    bgr = image.astype(np.float32)
    return ((bgr[..., 2] * 0.2989 + bgr[..., 1] * 0.5870
             + bgr[..., 0] * 0.1140) / 255.0).astype(np.float32)


def _hpatches_preprocess(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = gray.shape
    source = torch.from_numpy(gray.copy()).float()[None, None]
    resized, matrix = tf1_bilinear_center_crop(source, (480, 640))
    result = resized.clamp(0, 1)[0, 0].numpy().astype(np.float32, copy=False)
    return result, matrix.cpu().numpy().astype(np.float64)


def _hpatches_preprocess_size(gray: np.ndarray, target_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    source = torch.from_numpy(gray.copy()).float()[None, None]
    resized, matrix = tf1_bilinear_center_crop(source, target_hw)
    return resized.clamp(0, 1)[0, 0].numpy().astype(np.float32, copy=False), matrix.cpu().numpy().astype(np.float64)


def _hpatches_eval_homography(original, transform0, transform1):
    if np.array_equal(original, np.eye(3)) and np.array_equal(transform0, transform1):
        return original
    return transform1 @ original @ np.linalg.inv(transform0)


def _empty_hpatches_row(pair: dict[str, Any], k: int, mode: str) -> dict[str, Any]:
    return {"pair_id": pair["pair_id"], "sequence": pair["sequence"],
        "alteration": pair["alteration"], "image": pair["image"], "top_k": k,
        "protocol_id": MULTI_TOPK_PROTOCOL_ID if mode == "multi_topk" else HPATCHES_PRIMARY_PROTOCOL_ID,
        "matching_profile_id": HPATCHES_PRIMARY_PROTOCOL_ID,
        "cache_metric_protocol_id": HPATCHES_CACHE_PROTOCOL_ID,
        "multi_topk_protocol_id": MULTI_TOPK_PROTOCOL_ID if mode == "multi_topk" else None}


def _select_visible(points: np.ndarray, H: np.ndarray, target_hw: tuple[int, int], k: int):
    projected = project_xy(points, H)
    h, w = target_hw
    visible = (np.isfinite(projected).all(1) & (projected[:, 0] >= 0) &
               (projected[:, 0] < w) & (projected[:, 1] >= 0) & (projected[:, 1] < h))
    return np.flatnonzero(visible)[:k]


def _repeatability_hp(first: np.ndarray, second: np.ndarray, H: np.ndarray,
                      target_hw: tuple[int, int], k: int, *, prefix_first: bool = False) -> dict[str, Any]:
    if prefix_first:
        p0, p1 = first[:k], second[:k]
        i0 = _select_visible(p0, H, target_hw, k)
        i1 = _select_visible(p1, np.linalg.inv(H), target_hw, k)
    else:
        p0 = first[_select_visible(first, H, target_hw, k)]
        p1 = second[_select_visible(second, np.linalg.inv(H), target_hw, k)]
        i0, i1 = np.arange(len(p0)), np.arange(len(p1))
    d0, d1 = np.full(len(i0), np.inf), np.full(len(i1), np.inf)
    if len(p0) and len(p1):
        distances = np.linalg.norm(project_xy(p0, H)[:, None] - p1[None], axis=-1)
        distances[~np.isfinite(distances)] = np.inf
        d0, d1 = distances.min(axis=1)[i0], distances.min(axis=0)[i1]
    good0, good1 = d0 <= 3.0, d1 <= 3.0
    errors = np.concatenate((d0[good0], d1[good1]))
    denominator = len(i0) + len(i1)
    repeated = int(good0.sum() + good1.sum())
    return {"repeatability": repeated / denominator if denominator else 0.0,
            "localization_error": float(errors.mean()) if len(errors) else None,
            "repeatability_points0": len(i0), "repeatability_points1": len(i1),
            "eligible_queries": denominator, "repeated_queries": repeated}


def _hpatches_pair_metric(pair: dict[str, Any], f0: dict[str, Any], f1: dict[str, Any],
                          H: np.ndarray, *, top_k: int, mode: str,
                          repeatability_H: np.ndarray | None = None,
                          repeatability_hw: tuple[int, int] = (480, 640),
                          repeatability_k: int = 1000) -> tuple[dict[str, Any], dict[str, Any]]:
    i0, i1 = np.arange(min(len(f0["keypoints"]), top_k)), np.arange(min(len(f1["keypoints"]), top_k))
    p0, p1 = f0["keypoints"][i0], f1["keypoints"][i1]
    d0, d1 = f0["descriptors"][i0], f1["descriptors"][i1]
    matches, distances = mutual_nearest_matches(d0, d1)
    source = p0[matches[:, 0]] if len(matches) else np.empty((0, 2), np.float64)
    target = p1[matches[:, 1]] if len(matches) else np.empty((0, 2), np.float64)
    residual = np.linalg.norm(project_xy(source, H) - target, axis=1) if len(matches) else np.empty(0)
    denominator = min(len(p0), len(p1))
    row = _empty_hpatches_row(pair, top_k, mode)
    row.update({"image0": pair["image0"], "image1": pair["image1"],
        "image0_sha256": pair["image0_sha256"], "image1_sha256": pair["image1_sha256"],
        "gt_sha256": pair["gt_sha256"], "homography_eval_sha256": canonical_sha256(H.tolist()),
        "detected_image0": int(len(f0["keypoints"])), "detected_image1": int(len(f1["keypoints"])),
        "candidate_count0": len(p0), "candidate_count1": len(p1), "mnn_count": len(matches),
        "matching_score_denominator": denominator})
    for threshold in (1, 3, 5):
        correct = int(np.count_nonzero(residual <= threshold))
        row.update({f"correct_mnn_{threshold}": correct,
            f"precision_{threshold}": correct / len(matches) if len(matches) else 0.0,
            f"matching_score_{threshold}": correct / denominator if denominator else 0.0})
    # The corrected v2 rule estimates H from the complete MNN set before any GT
    # visibility or residual filtering. Failures remain in the all-pair accuracy denominator.
    seed_text = f"{HPATCHES_BASE_SEED}:{pair['sequence']}:{pair['image']}".encode()
    seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:4], "little") & 0x7fffffff
    geometry = {"estimation_failed": True, "failure_reason": "insufficient_matches",
                "inliers": 0, "corner_error": None, "correct_1": 0, "correct_3": 0, "correct_5": 0,
                "ransac_seed": seed}
    if len(source) >= 4:
        cv2.setRNGSeed(seed)
        try:
            H_est, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 3.0,
                                                     maxIters=2000, confidence=0.995)
        except cv2.error:
            H_est, inlier_mask = None, None
            geometry["failure_reason"] = "opencv_error"
        if (H_est is not None and inlier_mask is not None and H_est.shape == (3, 3)
                and np.isfinite(H_est).all() and np.linalg.matrix_rank(
                    H_est / np.max(np.abs(H_est)), tol=1e-12) == 3):
            mask = np.asarray(inlier_mask)
            if (mask.shape in ((len(source),), (len(source), 1))
                    and np.isin(mask, (0, 1)).all() and int(mask.sum()) >= 4):
                corners = np.array([[0., 0.], [639., 0.], [0., 479.], [639., 479.]])
                corner_error = float(np.linalg.norm(project_xy(corners, H_est)
                                                    - project_xy(corners, H), axis=1).mean())
                if math.isfinite(corner_error):
                    geometry = {"estimation_failed": False, "failure_reason": None,
                        "inliers": int(mask.sum()), "corner_error": corner_error,
                        "correct_1": int(corner_error <= 1), "correct_3": int(corner_error <= 3),
                        "correct_5": int(corner_error <= 5), "ransac_seed": seed,
                        "inlier_mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()}
                else:
                    geometry["failure_reason"] = "nonfinite_corner_error"
            else:
                geometry["failure_reason"] = "invalid_or_insufficient_inlier_mask"
        else:
            if geometry["failure_reason"] != "opencv_error":
                geometry["failure_reason"] = "invalid_or_missing_homography"
    if not len(p0) or not len(p1):
        geometry["failure_reason"] = "empty_detections"
    row.update(geometry)
    repeat_features0 = f0.get("repeatability_keypoints", f0["keypoints"])
    repeat_features1 = f1.get("repeatability_keypoints", f1["keypoints"])
    H_repeat = H if repeatability_H is None else repeatability_H
    # Both fixed and Pure Top-K protocols first freeze the score-ranked prefix.
    # Visibility limits the query population; every selected target remains a
    # nearest-neighbour candidate in the opposite image.
    row.update(_repeatability_hp(repeat_features0, repeat_features1, H_repeat,
                                 repeatability_hw, repeatability_k, prefix_first=True))
    details = {"match_indices": matches, "match_distances": distances,
               "forward_mnn_residual_px": residual,
               "H_eval": H, "ransac_seed": seed}
    return row, details


def _aggregate_hpatches(rows: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    if not rows:
        raise EvaluationError("cannot aggregate an empty HPatches result")
    summary: dict[str, Any] = {"protocol_id": MULTI_TOPK_PROTOCOL_ID if mode == "multi_topk" else HPATCHES_PRIMARY_PROTOCOL_ID,
        "matching_profile_id": rows[0]["matching_profile_id"],
        "cache_metric_protocol_id": HPATCHES_CACHE_PROTOCOL_ID,
        "multi_topk_protocol_id": MULTI_TOPK_PROTOCOL_ID if mode == "multi_topk" else None,
        "pairs": len(rows), "sequences": len({r["sequence"] for r in rows}),
        "empty_mnn_pairs": sum(r["mnn_count"] == 0 for r in rows),
        "homography_failures": sum(r["estimation_failed"] for r in rows)}
    for key in ("repeatability", "localization_error", "mnn_count", "candidate_count0", "candidate_count1"):
        values = [r[key] for r in rows if r[key] is not None]
        summary[f"macro_{key}"] = float(np.mean(values)) if values else None
    if all("detector_repeatability" in row for row in rows):
        for key in ("detector_repeatability", "detector_localization_error"):
            values = [r[key] for r in rows if r[key] is not None]
            summary[f"macro_{key}"] = float(np.mean(values)) if values else None
    mnn_total = sum(r["mnn_count"] for r in rows)
    score_denominator = sum(r["matching_score_denominator"] for r in rows)
    summary.update({"pooled_mnn_count": mnn_total, "pooled_matching_score_denominator": score_denominator,
                    "macro_denominator": len(rows), "pair_macro_precision_empty_pair": 0.0})
    for threshold in (1, 3, 5):
        correct = sum(r[f"correct_mnn_{threshold}"] for r in rows)
        summary.update({f"correct_mnn_{threshold}_total": correct,
            f"macro_precision_{threshold}": float(np.mean([r[f"precision_{threshold}"] for r in rows])),
            f"pooled_precision_{threshold}": correct / mnn_total if mnn_total else None,
            f"macro_matching_score_{threshold}": float(np.mean([r[f"matching_score_{threshold}"] for r in rows])),
            f"pooled_matching_score_{threshold}": correct / score_denominator if score_denominator else None,
            f"homography_accuracy_{threshold}": float(np.mean([r[f"correct_{threshold}"] for r in rows]))})
    return summary


def _pose_metric(pair: dict[str, Any], f0: dict[str, Any], f1: dict[str, Any],
                 *, dataset: str, top_k: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    p0, p1 = f0["keypoints"][:top_k], f1["keypoints"][:top_k]
    d0, d1 = f0["descriptors"][:top_k], f1["descriptors"][:top_k]
    match_indices, match_distances = mutual_nearest_matches(d0, d1)
    k0 = p0[match_indices[:, 0]] if len(match_indices) else np.empty((0, 2), np.float64)
    k1 = p1[match_indices[:, 1]] if len(match_indices) else np.empty((0, 2), np.float64)
    if dataset == "megadepth1500":
        sx0, sy0 = f0["resize_scale"]
        sx1, sy1 = f1["resize_scale"]
        camera0 = {"K": resize_intrinsics_colmap(pair["view0"]["K"], (sx0, sy0)),
                   "dist": pair["view0"]["dist"]}
        camera1 = {"K": resize_intrinsics_colmap(pair["view1"]["K"], (sx1, sy1)),
                   "dist": pair["view1"]["dist"]}
        R_gt, t_gt, convention = pair["R_gt"], pair["t_gt"], "colmap_corner"
    else:
        ow0, oh0 = f0["original_size"]
        ow1, oh1 = f1["original_size"]
        rw0, rh0 = f0["resized_size"]
        rw1, rh1 = f1["resized_size"]
        camera0 = {"K": resize_intrinsics_scannet(pair["K0"], (rw0, rh0), (ow0, oh0)),
                   "dist": np.zeros(4, dtype=np.float64)}
        camera1 = {"K": resize_intrinsics_scannet(pair["K1"], (rw1, rh1), (ow1, oh1)),
                   "dist": np.zeros(4, dtype=np.float64)}
        R_gt, t_gt, convention = pair["T01"][:3, :3], pair["T01"][:3, 3], "integer_pixel_center"
    seed = POSE_RANSAC_BASE_SEED + int(pair["pair_id"])
    pose = estimate_pose_v3(k0, k1, camera0, camera1, R_gt, t_gt,
                             seed=seed, convention=convention)
    row = {"pair_id": int(pair["pair_id"]), "scene_id": pair.get("scene_id"),
        "image0": pair["image0"], "image1": pair["image1"],
        "image0_sha256": pair["image0_sha256"], "image1_sha256": pair["image1_sha256"],
        "pair_sha256": pair["pair_sha256"], "gt_sha256": pair["gt_sha256"],
        "protocol_id": POSE_PROTOCOL_ID, "top_k": top_k,
        "detected_points0": len(f0["keypoints"]), "detected_points1": len(f1["keypoints"]),
        "selected_points0": len(p0), "selected_points1": len(p1),
        "top_k_shortfall0": max(0, top_k - len(p0)),
        "top_k_shortfall1": max(0, top_k - len(p1)),
        "mnn_count": len(match_indices), "mnn_distance_mean": float(np.mean(match_distances)) if len(match_distances) else None,
        "eligible_pose_queries": len(match_indices), "ransac_seed": seed, **pose}
    return row, k0, k1


def _aggregate_pose(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise EvaluationError("cannot aggregate an empty pose result")
    errors = [float(row["pose_error_deg"]) for row in rows]
    auc = official_pose_auc(errors, (5, 10, 20))
    finite = [row for row in rows if row["pose_auc_success"]]
    return {"protocol_id": POSE_PROTOCOL_ID, "pairs": len(rows),
        "pose_successes": sum(bool(row["pose_success"]) for row in rows),
        "auc_successes": len(finite), "failed_pairs_in_auc_denominator": len(rows) - len(finite),
        "failure_reasons": dict(sorted((reason, sum(row.get("failure_reason") == reason for row in rows))
                                       for reason in {row.get("failure_reason") for row in rows if row.get("failure_reason")})),
        "detected_points0_macro": float(np.mean([row["detected_points0"] for row in rows])),
        "detected_points1_macro": float(np.mean([row["detected_points1"] for row in rows])),
        "mnn_macro": float(np.mean([row["mnn_count"] for row in rows])),
        "essential_support_macro": float(np.mean([row["essential_ransac_support"] for row in rows])),
        "cheirality_support_macro": float(np.mean([row["recover_pose_cheirality_support"] for row in rows])),
        "rotation_error_successful_macro_deg": float(np.mean([row["rotation_error_deg"] for row in finite])) if finite else None,
        "translation_error_successful_macro_deg": float(np.mean([row["translation_error_deg"] for row in finite])) if finite else None,
        "pose_auc": {str(key): value for key, value in auc.items()},
        "auc_integral": "trapezoid of empirical recall through threshold divided by threshold; all pair failures are +infinity"}


def _bootstrap_pose_topk(rows_by_k: dict[int, list[dict[str, Any]]], *, dataset: str) -> dict[str, Any]:
    reference_k = 2000
    reference = {int(row["pair_id"]): float(row["pose_error_deg"])
                 for row in rows_by_k[reference_k]}
    cluster = {int(row["pair_id"]): (str(row.get("scene_id")) if dataset == "scannet1500"
                                     else str(row["pair_id"]))
               for row in rows_by_k[reference_k]}
    output = {"protocol_id": MULTI_TOPK_PROTOCOL_ID, "reference_k": reference_k,
              "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
              "unit": "scene_id" if dataset == "scannet1500" else "pair_id (fixed two-reconstruction benchmark only)",
              "comparisons": {}}
    for k in TOP_K_VALUES[:-1]:
        other = {int(row["pair_id"]): float(row["pose_error_deg"]) for row in rows_by_k[k]}
        if set(other) != set(reference):
            raise EvaluationError("paired Pose bootstrap requires identical fixed pair identities for every K")
        output["comparisons"][str(k)] = paired_pose_auc_bootstrap(
            other, reference, cluster, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    return output


def run_hpatches_evaluation(paths: RepositoryPaths | str | Path, *, checkpoint_path: str,
                            run_id: str, mode: str = "formal", device: str = "cpu",
                            limit: int | None = None, multi_topk: bool = False,
                            profile: str = "historical", threshold=None, nms_size=None,
                            top_k=None, progress=None) -> dict[str, Any]:
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    _execution_mode(mode, limit, device)
    if profile not in ("historical", "exact", "both"):
        raise EvaluationError("HPatches profile must be historical, exact or both")
    if mode == "formal" and (threshold is not None or nms_size is not None or top_k is not None):
        raise EvaluationError("formal HPatches settings are fixed")
    pairs, dataset_manifest = hpatches_pairs(paths, verify_all=True, limit=limit,
                                             fixed=mode == "formal", progress=progress)
    model, checkpoint = _load_eval_model(paths, checkpoint_path, device, descriptors=True)
    protocol_mode = "multi_topk" if multi_topk else "fixed"
    if multi_topk and top_k is not None:
        raise EvaluationError("Multi Top-K uses the fixed K inventory")
    threshold = (0.0 if multi_topk else 0.001) if threshold is None else threshold
    nms_size = 8 if nms_size is None else nms_size
    k_values = TOP_K_VALUES if multi_topk else (1000 if top_k is None else top_k,)
    config = {"mode": mode, "device": device, "limit": limit,
        "protocol_id": MULTI_TOPK_PROTOCOL_ID if multi_topk else HPATCHES_PRIMARY_PROTOCOL_ID,
        "cache_metric_protocol_id": HPATCHES_CACHE_PROTOCOL_ID,
        "resize_hw": [480, 640], "resize_protocol": "TF1 bilinear half_pixel_centers=False center crop",
        "descriptor_profile": profile, "detector_threshold_inclusive": 0.0 if multi_topk else 0.001,
        "matching_threshold_inclusive": threshold,
        "zero_score_candidates": "excluded" if multi_topk else None,
        "matching_nms_size": nms_size,
        "detector_resolution_hw": [240, 320],
        "detector_nms_size": 4, "detector_selection": "score prefix before GT visibility",
        "matching_top_k": list(k_values),
        "mnn": "BF L2 crossCheck", "candidate_policy": "global_score before GT visibility",
        "homography_accuracy_denominator": "all pairs; estimation failure is incorrect",
        "ransac": {"method": "cv2.RANSAC", "threshold_px": 3.0, "max_iterations": 2000,
                   "confidence": 0.995, "seed_policy": "sha256(base_seed:sequence:image), low31 bits",
                   "base_seed": HPATCHES_BASE_SEED},
        "bootstrap": {"unit": "sequence", "replicates": 2000, "seed": 0},
        "optimizer_updates": 0, "device": device}
    work_pairs = pairs[:limit] if limit is not None else pairs
    run = _EvaluationRun(paths, "hpatches", run_id, config, checkpoint, dataset_manifest,
                         expected_rows=_pair_row_inventory(work_pairs, k_values))
    try:
        rows_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in k_values}
        exact_rows = {k: [] for k in k_values}
        for pair in progress_iter(work_pairs, progress, "HPatches pair evaluation", len(work_pairs)):
            if (sha256_file(pair["image0_path"]) != pair["image0_sha256"]
                    or sha256_file(pair["image1_path"]) != pair["image1_sha256"]
                    or sha256_file(pair["gt_path"]) != pair["gt_sha256"]):
                raise EvaluationError("HPatches image or homography identity changed before inference")
            gray0, gray1 = _hpatches_gray(pair["image0_path"]), _hpatches_gray(pair["image1_path"])
            resized0, A0 = _hpatches_preprocess(gray0)
            resized1, A1 = _hpatches_preprocess(gray1)
            H = _hpatches_eval_homography(pair["homography_original"], A0, A1)
            # Extract through Top2000 once; each K creates a fresh point and
            # descriptor subset and independently reruns MNN and geometry.
            all0 = _features(model, resized0, nms_size=nms_size,
                threshold=threshold, top_k=max(k_values),
                descriptor_profile="hpatches_legacy_global_v2", positive_only=multi_topk,
                also_exact=profile in ("exact", "both"))
            all1 = _features(model, resized1, nms_size=nms_size,
                threshold=threshold, top_k=max(k_values),
                descriptor_profile="hpatches_legacy_global_v2", positive_only=multi_topk,
                also_exact=profile in ("exact", "both"))
            detector0, A0_low = _hpatches_preprocess_size(gray0, (240, 320))
            detector1, A1_low = _hpatches_preprocess_size(gray1, (240, 320))
            detector_threshold = 0.0 if multi_topk else 0.001
            det0 = _features(model, detector0, nms_size=4, threshold=detector_threshold,
                             top_k=max(k_values), positive_only=multi_topk, descriptor_profile="none")
            det1 = _features(model, detector1, nms_size=4, threshold=detector_threshold,
                             top_k=max(k_values), positive_only=multi_topk, descriptor_profile="none")
            H_low = _hpatches_eval_homography(pair["homography_original"], A0_low, A1_low)
            for k in k_values:
                row, _ = _hpatches_pair_metric(pair, all0, all1, H, top_k=k, mode=protocol_mode,
                    repeatability_H=H, repeatability_hw=(480, 640),
                    repeatability_k=k if multi_topk else 1000)
                detector = _repeatability_hp(det0["keypoints"], det1["keypoints"], H_low,
                                             (240, 320), k, prefix_first=True)
                row.update({f"detector_{key}": value for key, value in detector.items()})
                row.update({"detector_resolution_hw": [240, 320],
                            "detector_nms_size": 4,
                            "detector_nms4_count0": len(det0["keypoints"]),
                            "detector_nms4_count1": len(det1["keypoints"]),
                            "detector_top_k_shortfall0": max(0, k - len(det0["keypoints"])),
                            "detector_top_k_shortfall1": max(0, k - len(det1["keypoints"])),
                            "top_k_shortfall0": max(0, k - row["candidate_count0"]),
                            "top_k_shortfall1": max(0, k - row["candidate_count1"])})
                if profile in ("exact", "both"):
                    f0 = {**all0, "descriptors": all0["descriptors_exact"]}
                    f1 = {**all1, "descriptors": all1["descriptors_exact"]}
                    exact, _ = _hpatches_pair_metric(pair, f0, f1, H, top_k=k, mode=protocol_mode,
                        repeatability_H=H, repeatability_hw=(480, 640),
                        repeatability_k=k if multi_topk else 1000)
                    exact["matching_profile_id"] = "exact_pixel_center_v3"
                    exact.update({key: value for key, value in row.items()
                                  if key.startswith("detector_") or key.endswith("shortfall0") or key.endswith("shortfall1")})
                    exact_rows[k].append(exact)
                    if profile == "both":
                        row["exact_3_5"] = exact
                    else:
                        exact.update({key: value for key, value in row.items()
                                      if key.startswith("detector_") or key.endswith("shortfall0") or key.endswith("shortfall1")})
                        row = exact
                rows_by_k[k].append(row)
        summaries = {str(k): _aggregate_hpatches(rows, mode=protocol_mode)
                     for k, rows in rows_by_k.items()}
        summary = {"status": "FIXTURE_COMPLETED" if mode == "fixture" else "COMPLETED",
                   "protocol_id": config["protocol_id"], "protocol_mode": protocol_mode,
                   "per_k": summaries, "fixed_dataset_pair_count": 580 if mode == "formal" else None,
                   "executed_pair_count": len(work_pairs), "subgroups": {
                       "illumination": sum(row["alteration"] == "i" for row in rows_by_k[k_values[0]]),
                       "viewpoint": sum(row["alteration"] == "v" for row in rows_by_k[k_values[0]])},
                   "all_pair_accuracy_denominator": len(work_pairs),
                   "fixture_only": mode == "fixture"}
        all_rows = [row for k in k_values for row in rows_by_k[k]]
        bootstrap = {}
        if multi_topk and limit is None and len({p["sequence"] for p in work_pairs}) >= 2:
            # Sequence-level paired resampling of the complete selected inventory.
            for k in TOP_K_VALUES[:-1]:
                bootstrap[str(k)] = _bootstrap_hpatches_metric(
                    rows_by_k[k], rows_by_k[2000], key="precision_3", replicates=2000, seed=0)
        summary["paired_bootstrap"] = (bootstrap if bootstrap or not multi_topk else
            {"status": "NOT_ESTIMATED", "reason": "limited subset or fewer than two sequences"})
        if profile == "both":
            summary["exact_3_5_per_k"] = {str(k): _aggregate_hpatches(exact_rows[k], mode=protocol_mode)
                                          for k in k_values}
        return run.finish(all_rows, summary, {"multi_topk_k_values": list(k_values)}, progress=progress)
    except BaseException as error:
        run.fail(error)
        raise


def _bootstrap_hpatches_metric(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]],
                               *, key: str, replicates: int, seed: int) -> dict[str, Any]:
    a = {(r["sequence"], r["image"]): r[key] for r in rows_a}
    b = {(r["sequence"], r["image"]): r[key] for r in rows_b}
    if (not a or len(a) != len(rows_a) or len(b) != len(rows_b) or set(a) != set(b) or type(replicates) is not int or replicates < 1
            or type(seed) is not int):
        raise EvaluationError("HPatches paired bootstrap requires identical sequence/image keys")
    sequences = sorted({sequence for sequence, _ in a})
    if any(value is not None and
           (type(value) not in (int, float) or not math.isfinite(float(value)))
           for value in (*a.values(), *b.values())):
        raise EvaluationError("HPatches bootstrap metrics must be finite numbers or null")
    sums_a = np.asarray([sum(float(a[(sequence, image)]) for s, image in a
                             if s == sequence and a[(s, image)] is not None)
                         for sequence in sequences], dtype=np.float64)
    sums_b = np.asarray([sum(float(b[(sequence, image)]) for s, image in b
                             if s == sequence and b[(s, image)] is not None)
                         for sequence in sequences], dtype=np.float64)
    counts_a = np.asarray([sum(s == sequence and a[(s, image)] is not None for s, image in a)
                           for sequence in sequences], dtype=np.int64)
    counts_b = np.asarray([sum(s == sequence and b[(s, image)] is not None for s, image in b)
                           for sequence in sequences], dtype=np.int64)
    if not counts_a.sum() or not counts_b.sum():
        raise EvaluationError("HPatches paired bootstrap has no valid metric observations")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        sampled = rng.integers(0, len(sequences), size=len(sequences))
        denominator_a, denominator_b = counts_a[sampled].sum(), counts_b[sampled].sum()
        if denominator_a and denominator_b:
            deltas.append(float(sums_b[sampled].sum() / denominator_b
                                - sums_a[sampled].sum() / denominator_a))
    return {"unit": "sequence", "sequences": len(sequences), "pairs": len(a),
            "replicates": replicates, "valid_replicates": len(deltas), "seed": seed,
            "estimate_b_minus_a": float(sums_b.sum() / counts_b.sum()
                                         - sums_a.sum() / counts_a.sum()),
            "low_95": float(np.quantile(deltas, 0.025)) if deltas else None,
            "high_95": float(np.quantile(deltas, 0.975)) if deltas else None,
            "same_pair_identity": True, "equivalence_claim": False}


def _pose_gray(path: Path) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.dtype != np.uint8 or gray.ndim != 2:
        raise EvaluationError(f"pose image failed grayscale decode: {path.name}")
    original_hw = tuple(map(int, gray.shape))
    resized, scales = resize_gray_long_edge(gray, 640)
    return resized, scales, original_hw


def _depth_sample_integer_mm(depth: np.ndarray, uv: np.ndarray):
    raw_depth = np.asarray(depth)
    points = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if raw_depth.dtype != np.uint16 or raw_depth.ndim != 2:
        raise EvaluationError("ScanNet raw depth must be uint16 millimeters")
    h, w = raw_depth.shape
    n = len(points)
    x, y = points[:, 0], points[:, 1]
    inside = (np.isfinite(points).all(1) & (x >= -0.5) & (x < w - 0.5)
              & (y >= -0.5) & (y < h - 0.5))
    ix, iy = np.zeros(n, np.int32), np.zeros(n, np.int32)
    ix[inside] = np.clip(np.rint(x[inside]).astype(np.int32), 0, w - 1)
    iy[inside] = np.clip(np.rint(y[inside]).astype(np.int32), 0, h - 1)
    raw = np.zeros(n, np.uint16)
    raw[inside] = raw_depth[iy[inside], ix[inside]]
    low, high = np.full(n, 65536, np.int32), np.zeros(n, np.int32)
    count = np.zeros(n, np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = ix + dx, iy + dy
            valid = inside & (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            values = np.zeros(n, np.int32)
            values[valid] = raw_depth[ny[valid], nx[valid]].astype(np.int32)
            good = valid & (values > 0)
            low[good] = np.minimum(low[good], values[good])
            high[good] = np.maximum(high[good], values[good])
            count[good] += 1
    discontinuous = (raw > 0) & (count >= 2) & ((high - low) > 100)
    return raw, inside, discontinuous


def _depth_reprojection(k_src: np.ndarray, k_tgt: np.ndarray, depth_src: np.ndarray,
                        depth_tgt: np.ndarray, K_src: np.ndarray, K_tgt: np.ndarray,
                        K_depth: np.ndarray, T_tgt_src: np.ndarray,
                        target_rgb_hw: tuple[int, int]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n = len(k_src)
    status = np.full(n, 2, np.uint8)  # source depth invalid/zero
    error = np.full(n, np.nan, np.float64)
    p = np.column_stack((k_src.astype(np.float64), np.ones(n)))
    depth_uv_h = (K_depth @ np.linalg.inv(K_src) @ p.T).T
    depth_uv = depth_uv_h[:, :2] / depth_uv_h[:, 2:3]
    raw_src, src_inside, src_disc = _depth_sample_integer_mm(depth_src, depth_uv)
    status[~src_inside] = 1
    status[src_inside & (raw_src == 0)] = 2
    status[src_inside & (raw_src > 0) & src_disc] = 3
    source_ok = src_inside & (raw_src > 0) & ~src_disc
    pred = np.full((n, 2), np.nan, np.float64)
    if source_ok.any():
        z0 = raw_src[source_ok].astype(np.float64) / 1000.0
        X0 = (np.linalg.inv(K_src) @ p[source_ok].T) * z0[None]
        X1 = T_tgt_src[:3, :3] @ X0 + T_tgt_src[:3, 3:4]
        projected = K_tgt @ X1
        xy = (projected[:2] / projected[2:3]).T
        local = np.flatnonzero(source_ok)
        pred[local] = xy
        error[local] = np.linalg.norm(xy - k_tgt[source_ok], axis=1)
        behind = X1[2] <= 0
        status[local[behind]] = 4
        rgb_h, rgb_w = target_rgb_hw
        fov = (xy[:, 0] >= 0) & (xy[:, 0] < rgb_w) & (xy[:, 1] >= 0) & (xy[:, 1] < rgb_h)
        status[local[~behind & ~fov]] = 5
        projectable = ~behind & fov
        if projectable.any():
            qd = K_depth @ X1[:, projectable]
            uv_tgt = (qd[:2] / qd[2:3]).T
            raw_tgt, tgt_inside, tgt_disc = _depth_sample_integer_mm(depth_tgt, uv_tgt)
            target_ids = local[projectable]
            status[target_ids[~tgt_inside]] = 6
            status[target_ids[tgt_inside & (raw_tgt == 0)]] = 7
            status[target_ids[tgt_inside & (raw_tgt > 0) & tgt_disc]] = 8
            valid = tgt_inside & (raw_tgt > 0) & ~tgt_disc
            z_mm = X1[2, projectable][valid] * 1000.0
            delta = raw_tgt[valid].astype(np.float64) - z_mm
            tolerance = 30.0 + 0.02 * z_mm
            valid_ids = target_ids[valid]
            status[valid_ids[delta < -tolerance]] = 9
            status[valid_ids[delta > tolerance]] = 10
            status[valid_ids[(delta >= -tolerance) & (delta <= tolerance)]] = 0
    visible = status == 0
    summary = {"status_counts": {str(code): int(np.sum(status == code)) for code in range(11)},
        "evaluable_visible": int(visible.sum()),
        "correct1": int(np.sum(visible & (error <= 1))),
        "correct3": int(np.sum(visible & (error <= 3))),
        "correct5": int(np.sum(visible & (error <= 5))),
        "precision1": float(np.sum(visible & (error <= 1)) / visible.sum()) if visible.any() else None,
        "precision3": float(np.sum(visible & (error <= 3)) / visible.sum()) if visible.any() else None,
        "precision5": float(np.sum(visible & (error <= 5)) / visible.sum()) if visible.any() else None,
        "total_mnn": n,
        "status_sha256": hashlib.sha256(status.tobytes()).hexdigest()}
    return summary, visible, error


def _aggregate_depth(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("forward", "reverse")
    out = {"pairs": len(rows), "depth_profile_id": "scannet_integer_mm_discontinuity_gt100mm_v2"}
    for direction in keys:
        valid = sum(row[direction]["evaluable_visible"] for row in rows)
        for threshold in (1, 3, 5):
            correct = sum(row[direction][f"correct{threshold}"] for row in rows)
            out[f"{direction}_correct{threshold}"] = correct
            out[f"{direction}_evaluable_visible"] = valid
            out[f"{direction}_precision{threshold}"] = correct / valid if valid else None
        statuses = defaultdict(int)
        for row in rows:
            for status, count in row[direction]["status_counts"].items():
                statuses[status] += count
        out[f"{direction}_status_counts"] = dict(sorted(statuses.items(), key=lambda item: int(item[0])))
    visible_both = sum(row["bidirectional"]["evaluable_visible"] for row in rows)
    correct_both = sum(row["bidirectional"]["correct3"] for row in rows)
    out.update(bidirectional_evaluable=visible_both, bidirectional_correct3=correct_both,
               bidirectional_precision3=correct_both / visible_both if visible_both else None)
    return out


def _extract_pose_image(model: SuperPoint, path: Path, *, top_k: int,
                        threshold: float, nms_size: int, profile: str,
                        dataset: str, expected_sha256: str | None = None,
                        positive_only: bool = False) -> dict[str, Any]:
    gray, scales, original_hw = _pose_gray(path)
    image_sha = sha256_file(path)
    if expected_sha256 is not None and image_sha != expected_sha256:
        raise EvaluationError(f"pose image SHA changed before inference: {path.name}")
    features = _features(model, gray, nms_size=nms_size, threshold=threshold,
                         top_k=top_k, descriptor_profile=profile, positive_only=positive_only)
    width, height = original_hw[1], original_hw[0]
    rw, rh = gray.shape[1], gray.shape[0]
    features.update({"resize_scale": scales, "original_size": (width, height),
                     "resized_size": (rw, rh), "image_sha256": image_sha})
    return features


def _run_pose(paths: RepositoryPaths, *, dataset: str, checkpoint_path: str, run_id: str,
              mode: str, device: str, limit: int | None, multi_topk: bool = False,
              threshold=None, nms_size=None, top_k=None, progress=None) -> dict[str, Any]:
    _execution_mode(mode, limit, device)
    if mode == "formal" and any(v is not None for v in (threshold, nms_size, top_k)):
        raise EvaluationError("formal pose settings are fixed")
    if multi_topk and top_k is not None:
        raise EvaluationError("Multi Top-K uses the fixed K inventory")
    threshold = (0.0 if multi_topk else 0.001) if threshold is None else threshold
    nms_size = 8 if nms_size is None else nms_size
    if dataset == "megadepth1500":
        pairs, dataset_manifest = megadepth_pairs(paths, verify_all=True, limit=limit,
            fixed=mode == "formal", progress=progress)
    else:
        pairs, dataset_manifest = scannet_pairs(paths, verify_all=True, limit=limit,
            fixed=mode == "formal", progress=progress)
    model, checkpoint = _load_eval_model(paths, checkpoint_path, device, descriptors=True)
    k_values = TOP_K_VALUES if multi_topk else (1000 if top_k is None else top_k,)
    config = {"mode": mode, "device": device,
        "protocol_id": MULTI_TOPK_PROTOCOL_ID if multi_topk else POSE_PROTOCOL_ID,
        "pose_protocol_id": POSE_PROTOCOL_ID, "limit": limit,
        "resize_long_edge": 640, "resize_sampling": "OpenCV AREA down / LINEAR up",
        "threshold": threshold, "threshold_inclusive": True,
        "zero_score_candidates": "excluded" if multi_topk else None,
        "nms_size": nms_size, "top_k": list(k_values),
        "descriptor_profile": "descriptor_pixel_center_exact_align_corners_false_zeros_v1",
        "descriptor_sampling": "bilinear align_corners=False; normalize coarse and sparse; eps=1e-6",
        "matcher": "OpenCV BF L2 crossCheck=True; no ratio/distance threshold",
        "ransac": {"method": "Essential RANSAC", "normalized_threshold": "1 / mean(resized fx,fy)",
            "probability": 0.99999, "max_iterations": 1000, "recoverPose_distanceThresh": 1e9,
            "opencv_rng_base_seed": POSE_RANSAC_BASE_SEED,
            "opencv_sampler_reproducibility": "OpenCV/build dependent; seed recorded, no guarantee on OpenCV 4.14 classic sampler"},
        "camera_convention": "COLMAP +0.5 point / scaled K" if dataset == "megadepth1500"
            else "ScanNet integer pixel centers and half-pixel K resize",
        "pose_error": "max(rotation, sign-invariant translation direction); failed pair is +infinity in AUC",
        "auc_thresholds_deg": [5, 10, 20], "auc_integration": "trapezoid / threshold; failures retained",
        "bootstrap": {"unit": "pair_id" if dataset == "megadepth1500" else "scene_id",
            "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
        "optimizer_updates": 0}
    work_pairs = pairs[:limit] if limit is not None else pairs
    run = _EvaluationRun(paths, dataset, run_id, config, checkpoint, dataset_manifest,
                         expected_rows=_pair_row_inventory(work_pairs, k_values, depth=dataset == "scannet1500"))
    try:
        rows_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in k_values}
        depth_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in k_values}
        feature_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        cache_cap = 32
        expected_image_hashes = {}
        for pair in pairs:
            expected_image_hashes[str(pair["image0_path"])] = pair["image0_sha256"]
            expected_image_hashes[str(pair["image1_path"])] = pair["image1_sha256"]

        def get_feature(path: Path, *, top_k: int) -> dict[str, Any]:
            identity = (str(path), top_k, 0.0 if multi_topk else 0.001)
            key = canonical_sha256(identity)
            if key in feature_cache:
                feature_cache.move_to_end(key)
                return feature_cache[key]
            value = _extract_pose_image(model, path, top_k=top_k,
                threshold=threshold, nms_size=nms_size,
                profile="exact_pixel_center_v3", dataset=dataset,
                expected_sha256=expected_image_hashes[str(path)], positive_only=multi_topk)
            feature_cache[key] = value
            while len(feature_cache) > cache_cap:
                feature_cache.popitem(last=False)
            return value

        for pair in progress_iter(work_pairs, progress, f"{dataset} pair evaluation", len(work_pairs)):
            # One Top2000 extraction is reused, but matching and geometry are
            # independently rerun on each K subset.
            f0 = get_feature(pair["image0_path"], top_k=max(k_values))
            f1 = get_feature(pair["image1_path"], top_k=max(k_values))
            for k in k_values:
                row, k0, k1 = _pose_metric(pair, f0, f1, dataset=dataset, top_k=k)
                row["dataset_id"] = dataset
                if multi_topk:
                    row["multi_topk_protocol_id"] = MULTI_TOPK_PROTOCOL_ID
                rows_by_k[k].append(row)
                if dataset == "scannet1500":
                    Kd = pair["K_depth"]
                    if (sha256_file(pair["view0"]["depth_path"]) != pair["view0"]["depth_sha256"]
                            or sha256_file(pair["view1"]["depth_path"]) != pair["view1"]["depth_sha256"]):
                        raise EvaluationError("ScanNet depth image SHA changed before diagnostics")
                    depth0 = cv2.imread(str(pair["view0"]["depth_path"]), cv2.IMREAD_UNCHANGED)
                    depth1 = cv2.imread(str(pair["view1"]["depth_path"]), cv2.IMREAD_UNCHANGED)
                    h0, w0 = f0["image_hw"]
                    h1, w1 = f1["image_hw"]
                    original0 = (pair["view0"]["rgb_size_hw"][1], pair["view0"]["rgb_size_hw"][0])
                    original1 = (pair["view1"]["rgb_size_hw"][1], pair["view1"]["rgb_size_hw"][0])
                    forward, visible_forward, error_forward = _depth_reprojection(k0, k1, depth0, depth1,
                        resize_intrinsics_scannet(pair["K0"], (w0, h0), original0),
                        resize_intrinsics_scannet(pair["K1"], (w1, h1), original1), Kd,
                        pair["T01"], (h1, w1))
                    reverse, visible_reverse, error_reverse = _depth_reprojection(k1, k0, depth1, depth0,
                        resize_intrinsics_scannet(pair["K1"], (w1, h1), original1),
                        resize_intrinsics_scannet(pair["K0"], (w0, h0), original0), Kd,
                        np.linalg.inv(pair["T01"]), (h0, w0))
                    both = visible_forward & visible_reverse
                    both_correct = both & (np.maximum(error_forward, error_reverse) <= 3.0)
                    bidirectional = {"evaluable_visible": int(both.sum()),
                                     "correct3": int(both_correct.sum())}
                    depth_by_k[k].append({"pair_id": pair["pair_id"], "scene_id": pair["scene_id"],
                        "forward": forward, "reverse": reverse, "bidirectional": bidirectional, "image0_sha256": pair["image0_sha256"],
                        "image1_sha256": pair["image1_sha256"], "pair_sha256": pair["pair_sha256"]})
        summaries = {str(k): _aggregate_pose(rows) for k, rows in rows_by_k.items()}
        summary: dict[str, Any] = {"status": "FIXTURE_COMPLETED" if mode == "fixture" else "COMPLETED",
            "protocol_id": config["protocol_id"], "pose_protocol_id": POSE_PROTOCOL_ID,
            "dataset_id": dataset, "fixed_pair_count": 1500 if mode == "formal" else None,
            "executed_pair_count": len(work_pairs), "per_k": summaries,
            "fixture_only": mode == "fixture"}
        if multi_topk:
            groups = {p["scene_id"] if dataset == "scannet1500" else p["pair_id"] for p in work_pairs}
            if limit is None and len(groups) >= 2:
                summary["paired_bootstrap"] = _bootstrap_pose_topk(rows_by_k, dataset=dataset)
            else:
                summary["paired_bootstrap"] = {"status": "NOT_ESTIMATED",
                    "reason": "reduced CPU fixture/custom subset; no CI claim"}
        if dataset == "scannet1500":
            summary["depth_diagnostics"] = {str(k): _aggregate_depth(rows)
                                             for k, rows in depth_by_k.items()}
            summary["depth_gt_filtering_for_matching_or_ransac"] = False
        flat_rows = [row for k in k_values for row in rows_by_k[k]]
        if depth_by_k[k_values[0]]:
            flat_rows = [{"metric_family": "pose", **row} for row in flat_rows] + [
                {"metric_family": "depth", **row, "top_k": k}
                for k, values in depth_by_k.items() for row in values]
        return run.finish(flat_rows, summary,
            {"multi_topk_k_values": list(k_values), "independent_matching_and_geometry_per_k": bool(multi_topk)}, progress=progress)
    except BaseException as error:
        run.fail(error)
        raise


def run_megadepth_evaluation(paths: RepositoryPaths | str | Path, **kwargs) -> dict[str, Any]:
    return _run_pose(paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths)),
                     dataset="megadepth1500", **kwargs)


def run_scannet_evaluation(paths: RepositoryPaths | str | Path, **kwargs) -> dict[str, Any]:
    return _run_pose(paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths)),
                     dataset="scannet1500", **kwargs)


def run_multi_topk_evaluation(paths: RepositoryPaths | str | Path, *, dataset: str,
                              checkpoint_path: str, run_id: str, mode: str = "fixture",
                              device: str = "cpu", limit: int | None = 1) -> dict[str, Any]:
    if dataset == "hpatches":
        return run_hpatches_evaluation(paths, checkpoint_path=checkpoint_path, run_id=run_id,
            mode=mode, device=device, limit=limit, multi_topk=True)
    if dataset == "megadepth1500":
        return run_megadepth_evaluation(paths, checkpoint_path=checkpoint_path, run_id=run_id,
            mode=mode, device=device, limit=limit, multi_topk=True)
    if dataset == "scannet1500":
        return run_scannet_evaluation(paths, checkpoint_path=checkpoint_path, run_id=run_id,
            mode=mode, device=device, limit=limit, multi_topk=True)
    raise EvaluationError("Multi Top-K dataset must be hpatches, megadepth1500, or scannet1500")


def _minimum_cost_columns(cost: np.ndarray) -> np.ndarray:
    """Rectangular Hungarian assignment, with rows no greater than columns."""
    rows, columns = cost.shape
    row_price = np.zeros(rows + 1)
    column_price = np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=np.int64)
    previous = np.zeros_like(owner)
    for row in range(1, rows + 1):
        owner[0] = row
        current = 0
        used = np.zeros(columns + 1, dtype=bool)
        slack = np.full(columns + 1, np.inf)
        while True:
            used[current] = True
            available = np.flatnonzero(~used)
            reduced = cost[owner[current] - 1, available - 1] - row_price[owner[current]] - column_price[available]
            improved = available[reduced < slack[available]]
            previous[improved] = current
            slack[available] = np.minimum(slack[available], reduced)
            following = available[slack[available].argmin()]
            delta = slack[following]
            row_price[owner[used]] += delta
            column_price[used] -= delta
            slack[available] -= delta
            current = following
            if owner[current] == 0:
                break
        while current:
            following = previous[current]
            owner[current] = owner[following]
            current = following
    chosen = np.empty(rows, dtype=np.int64)
    occupied = np.flatnonzero(owner[1:])
    chosen[owner[occupied + 1] - 1] = occupied
    return chosen


def _shape_point_metrics(detected: np.ndarray, truth: np.ndarray, radius: float = 3.0) -> dict[str, Any]:
    detected = np.asarray(detected, dtype=np.float64).reshape(-1, 2)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(detected).all() or not np.isfinite(truth).all():
        raise EvaluationError("Shapes detector points and GT must be finite")
    _, unique_indices = np.unique(np.rint(truth), axis=0, return_index=True)
    truth = truth[np.sort(unique_indices)]
    errors = np.empty(0, dtype=np.float64)
    if len(detected) and len(truth):
        distances = np.linalg.norm(truth[:, None] - detected[None], axis=-1)
        if len(truth) > len(detected):
            distances = distances.T
        allowed = distances <= radius
        # A single miss costs more than every feasible distance combined.
        penalty = radius * (len(truth) + len(detected) + 1)
        chosen = _minimum_cost_columns(np.where(allowed, distances, penalty))
        selected = distances[np.arange(len(chosen)), chosen]
        errors = selected[selected <= radius]
    tp, fp, fn = len(errors), len(detected) - len(errors), len(truth) - len(errors)
    return {"match_radius_px": radius, "detected": len(detected), "ground_truth": len(truth),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision_numerator": tp, "precision_denominator": len(detected),
        "recall_numerator": tp, "recall_denominator": len(truth),
        "precision": tp / len(detected) if len(detected) else 0.0,
        "recall": tp / len(truth) if len(truth) else 0.0,
        "localization_error_mean_px": float(np.mean(errors)) if len(errors) else None,
        "localization_error_rmse_px": float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else None,
        "matched_distance_count": len(errors)}


SHAPES_RADII = (0.5, 1.0, 2.0, 3.0)


def _shapes_native120_detail(points, scores, truth):
    _, indices = np.unique(np.rint(truth), axis=0, return_index=True)
    truth = truth[np.sort(indices)]
    distances = np.linalg.norm(points[:, None] - truth[None], axis=-1)
    radius_rows = {}
    for radius in SHAPES_RADII:
        # The frozen AP uses score-ordered greedy hits. Fixed-radius GT recall
        # uses cardinality-first assignment independently.
        available = np.ones(len(truth), dtype=bool)
        hit_indices = []
        for index in np.flatnonzero((distances <= radius).any(axis=1)):
            eligible = np.flatnonzero(available & (distances[index] <= radius))
            if len(eligible):
                available[eligible[distances[index, eligible].argmin()]] = False
                hit_indices.append(int(index))
        radius_rows[f"{radius:g}"] = {
            "greedy_hit_indices": hit_indices,
            "matched_gt": _shape_point_metrics(points, truth, radius)["true_positive"]}
    edge = np.minimum.reduce((truth[:, 0], truth[:, 1], 159 - truth[:, 0], 119 - truth[:, 1])) < 16
    return {"radii": radius_rows, "ranks": scores.tolist(), "edge16_gt": int(edge.sum()),
            "edge16_matched_r3": _shape_point_metrics(points, truth[edge])["true_positive"]}


def _shapes_native120_summary(rows):
    ordered = sorted(rows, key=lambda row: row["sample_id"])
    ranks = np.concatenate([row["native120"]["ranks"] for row in ordered])
    order = np.argsort(-ranks, kind="stable")
    denominator = sum(row["ground_truth"] for row in rows)
    summary = {}
    for radius in SHAPES_RADII:
        key = f"{radius:g}"
        hits = []
        matched = 0
        for row in ordered:
            detail = row["native120"]["radii"][key]
            indices = detail["greedy_hit_indices"]
            hit = np.zeros(row["detected"], dtype=bool)
            if (len(indices) != len(set(indices))
                    or any(type(index) is not int or not 0 <= index < len(hit) for index in indices)
                    or len(indices) > detail["matched_gt"]
                    or not 0 <= detail["matched_gt"] <= min(row["ground_truth"], row["detected"])
                    or len(row["native120"]["ranks"]) != len(hit)):
                raise EvaluationError("Shapes AP hit indices or GT denominator are invalid")
            hit[indices] = True
            hits.append(hit)
            matched += detail["matched_gt"]
        ranks_of_hits = np.flatnonzero(np.concatenate(hits)[order])
        precision = (np.arange(len(ranks_of_hits)) + 1) / (ranks_of_hits + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        summary[f"AP@{key}"] = float(envelope.sum() / denominator) if denominator else None
        summary[f"GT_recall@{key}"] = matched / denominator if denominator else None
    edge_gt = sum(row["native120"]["edge16_gt"] for row in rows)
    edge_hits = sum(row["native120"]["edge16_matched_r3"] for row in rows)
    summary.update(edge16_gt=edge_gt, edge16_matched_r3=edge_hits,
                   edge16_recall_r3=edge_hits / edge_gt if edge_gt else None)
    return summary


def _run_shapes_detector(paths: RepositoryPaths, *, checkpoint_path: str, run_id: str,
                         mode: str, device: str, limit: int | None,
                         split: str = "test", threshold=None, nms_size=None, top_k=None,
                         progress=None) -> dict[str, Any]:
    from .shapes import verify_shapes_manifest
    native120 = split == "native120"
    if native120:
        files, dataset = shapes_native120(paths, limit=limit, fixed=mode == "formal", progress=progress)
        expected_mode = "phase8a4_independent"
    else:
        expected_mode = "fixture" if mode == "fixture" else "formal"
        root_rel = ("data/synthetic_shapes/fixtures/phase19c3_cpu_v1" if mode == "fixture"
                    else "data/synthetic_shapes/stage1_half_pixel_v1")
        root = paths.shapes_root(root_rel) if hasattr(paths, "shapes_root") else paths.artifact_path(root_rel)
        if mode == "formal":
            manifest = verify_shapes_manifest(root, expected_convention="half_pixel", progress=progress)
        else:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("dataset_id") != "synthetic_shapes_half_pixel_v1":
                raise EvaluationError("Shapes manifest must use half-pixel coordinates")
            expected_mode = manifest["generation_mode"]
        if manifest["generation_mode"] != expected_mode:
            raise EvaluationError(f"Shapes {mode} evaluation requires a {expected_mode} generation")
        from .paths import validate_relative_path
        files = [{**row, "image_path": root / str(validate_relative_path(row["image"])),
                  "gt_path": root / str(validate_relative_path(row["gt"]))}
                 for row in manifest["files"] if row["split"] == split]
        dataset = {"dataset_id": "synthetic_shapes_half_pixel_v1",
                   "root": root_rel, "generation_mode": expected_mode,
                   "manifest_sha256": sha256_file(root / "manifest.json"),
                   "split_sha256": manifest["split_sha256"][split],
                   "ground_truth_contract": manifest["ground_truth"]}
    if not files:
        raise EvaluationError(f"Shapes split is empty: {split}")
    work = files[:limit] if limit is not None else files
    if mode == "formal" and any(v is not None for v in (threshold, nms_size, top_k)):
        raise EvaluationError("formal detector settings are fixed")
    threshold = threshold if threshold is not None else (0.0 if native120 else 0.001)
    nms_size = 4 if nms_size is None else nms_size
    top_k = top_k if top_k is not None else (0 if native120 else 1000)
    model, checkpoint = _load_eval_model(paths, checkpoint_path, device, descriptors=False)
    config = {"mode": mode, "dataset_id": dataset["dataset_id"],
        "split": split, "split_profile": expected_mode, "device": device,
        "protocol_id": "phase10a_shapes_native120_v1" if native120 else "synthetic_shapes_gt_detector_v1",
        "threshold_inclusive": threshold, "nms_size": nms_size, "top_k": top_k, "match_radius_px": 3.0,
        "matching": "cardinality-first minimum-distance one-to-one assignment within 3 px",
        "optimizer_updates": 0}
    dataset.update(split_count=len(files), evaluated_count=len(work))
    run = _EvaluationRun(paths, "detector", run_id, config, checkpoint, dataset,
                         expected_rows=[{key: row[key] for key in ("sample_id", "image_sha256", "gt_sha256")}
                                        for row in work])
    try:
        rows = []
        for record in progress_iter(work, progress, f"Shapes {split} detector evaluation", len(work)):
            image_path, label_path = record["image_path"], record["gt_path"]
            if sha256_file(image_path) != record["image_sha256"] or sha256_file(label_path) != record["gt_sha256"]:
                raise EvaluationError(f"Shapes image/GT SHA mismatch: {record['sample_id']}")
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.dtype != np.uint8:
                raise EvaluationError(f"Shapes image decode failed: {record['sample_id']}")
            with np.load(label_path, allow_pickle=False) as gt_file:
                if not native120 and (set(gt_file.files) != {"points", "coordinate_order"}
                                      or str(gt_file["coordinate_order"]) != "xy"):
                    raise EvaluationError(f"Shapes GT schema is invalid: {record['sample_id']}")
                truth = np.asarray(gt_file["points"], dtype=np.float64).reshape(-1, 2)
            h, w = gray.shape
            if native120:
                if (h, w) != (120, 160) or len(truth) != record["gt_count"]:
                    raise EvaluationError("Shapes native120 dimensions or GT count changed")
                truth = truth[(truth >= 0).all(1) & (truth <= (w - 1, h - 1)).all(1)]
            features = _features(model, gray, nms_size=nms_size, threshold=threshold, top_k=top_k,
                                 descriptor_profile="none")
            metric = _shape_point_metrics(features["keypoints"], truth)
            if native120:
                metric["native120"] = _shapes_native120_detail(features["keypoints"], features["scores"], truth)
            rows.append({"sample_id": record["sample_id"], "image_sha256": record["image_sha256"],
                "gt_sha256": record["gt_sha256"], "score_sha256": features["score_sha256"],
                "image_hw": features["image_hw"], "threshold": threshold, "nms_size": nms_size,
                **metric})
        totals = {key: sum(int(row[key]) for row in rows)
                  for key in ("detected", "ground_truth", "true_positive", "false_positive", "false_negative")}
        summary = {"status": "FIXTURE_COMPLETED" if mode == "fixture" else "COMPLETED",
            "protocol_id": config["protocol_id"], "dataset_id": config["dataset_id"],
            "split": split, "images": len(rows), "pooled": totals,
            "precision": totals["true_positive"] / totals["detected"] if totals["detected"] else 0.0,
            "recall": totals["true_positive"] / totals["ground_truth"] if totals["ground_truth"] else 0.0,
            "macro_precision": float(np.mean([row["precision"] for row in rows])),
            "macro_recall": float(np.mean([row["recall"] for row in rows])),
            "fixture_only": mode == "fixture"}
        if native120:
            summary["frozen_native120"] = _shapes_native120_summary(rows)
        return run.finish(rows, summary, progress=progress)
    except BaseException as error:
        run.fail(error); raise


def _detector_edge_row(model: SuperPoint, path: Path, *, image_id: str,
                       expected_sha256: str | None = None) -> dict[str, Any]:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.dtype != np.uint8:
        raise EvaluationError(f"edge image decode failed: {image_id}")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise EvaluationError(f"edge image SHA mismatch: {image_id}")
    resized, _ = resize_gray_long_edge(gray, 640)
    feature = _features(model, resized, nms_size=8, threshold=0.0, top_k=2000,
                        positive_only=True)
    points = np.rint(feature["keypoints"]).astype(np.int64)
    h, w = resized.shape
    edge = np.minimum.reduce((points[:, 0], points[:, 1], w - 1 - points[:, 0], h - 1 - points[:, 1])) if len(points) else np.empty(0, np.int64)
    return {"image_id": image_id, "image_sha256": digest, "image_hw": list(resized.shape),
        "score_sha256": feature["score_sha256"], "detected_points": len(points),
        "edge8_numerator": int(np.count_nonzero(edge < 8)), "edge8_denominator": len(points),
        "edge8_fraction": float(np.mean(edge < 8)) if len(points) else 0.0,
        "artificial_mask_applied_before_inference": False}


class _DetectorProgress:
    def __init__(self, run: _EvaluationRun, stream, device: torch.device,
                 phase_totals: dict[str, int]):
        self.run, self.stream, self.device = run, stream, device
        self.phase_totals = phase_totals
        self.completed = 0
        self.forward_batches: dict[str, int] = defaultdict(int)
        self.gpu_uuid = (str(torch.cuda.get_device_properties(device).uuid)
                         if device.type == "cuda" else None)

    def observe_forward(self, model, inputs, output) -> None:
        image, = inputs
        scores = output["scores"]
        if (next(model.parameters()).device != self.device or image.device != self.device
                or scores.device != self.device or image.dtype != torch.float32
                or scores.dtype != torch.float32):
            raise EvaluationError("COCO detector forward did not use the selected device and FP32")
        self.forward_batches[str(image.shape[0])] += 1

    def phase(self, phase: str, image_id: str | None = None) -> None:
        now = time.monotonic()
        if image_id is None:
            self.phase_started = self.last_logged = now
            self.phase_completed = 0
        else:
            self.phase_completed += 1
            self.completed += 1
        planned = self.phase_totals[phase]
        if (image_id is not None and self.phase_completed != planned
                and self.phase_completed % 8 and now - self.last_logged < 5):
            return
        self.last_logged = now
        mean = ((now - self.phase_started) / self.phase_completed
                if self.phase_completed else None)
        gpu = None
        if self.device.type == "cuda":
            gpu = {"allocated_bytes": torch.cuda.memory_allocated(self.device),
                   "reserved_bytes": torch.cuda.memory_reserved(self.device),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)}
            try:
                sample = subprocess.check_output(
                    ["nvidia-smi", "--id", f"GPU-{self.gpu_uuid}", "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=1)
                gpu["utilization_pct"] = int(sample.strip())
            except (OSError, ValueError, subprocess.SubprocessError):
                gpu["utilization_pct"] = None
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "phase": phase, "image_id": image_id, "phase_processed": self.phase_completed,
                  "phase_planned": planned, "processed": self.completed,
                  "planned": sum(self.phase_totals.values()), "elapsed_seconds": now - self.run.started,
                  "phase_elapsed_seconds": now - self.phase_started,
                  "phase_seconds_per_image": mean,
                  "phase_remaining_seconds_estimate": None if mean is None else mean * (planned - self.phase_completed),
                  "device": str(self.device), "observed_forward_batches": dict(self.forward_batches), "gpu": gpu}
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.stream.flush()


def _run_coco_detector(paths: RepositoryPaths, *, checkpoint_path: str, run_id: str,
                       mode: str, device: str, limit: int | None,
                       fixed_cohort_subset: bool = False, progress=None) -> dict[str, Any]:
    from .coco import load_coco_stage2_cohorts
    from .teachers import positive_nms_candidates, sample_ha_sequence
    from .training.stage2_backend import configure_stage2_backend
    from .training.stage2_evaluation import (_artificial_rows, _edge_rows,
        _read_locked_edge_inventory, _score_candidates, _trajectory_input)
    from .training.selection import ARTIFICIAL_CONDITIONS, ARTIFICIAL_THRESHOLDS, COHORT_LOCKS
    if mode == "formal" and device != "cuda:0":
        raise EvaluationError("formal COCO Native/HA100 evaluation requires explicit cuda:0")
    target, backend = configure_stage2_backend(device)
    if target.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model, checkpoint = _load_eval_model(paths, checkpoint_path, str(target), descriptors=False)
    if not isinstance(model, MagicPoint):
        detector = MagicPoint(channels=model.channels).to(device=target).eval()
        state = model.state_dict()
        detector.load_state_dict({key: value for key, value in state.items()
                                  if key in detector.state_dict()}, strict=True)
        model = detector
    model.to(device=target, memory_format=torch.channels_last).eval()
    if any(p.device != target or p.dtype != torch.float32 for p in model.parameters()):
        raise EvaluationError("COCO detector weights must be FP32 on the selected device")
    if mode == "formal" or fixed_cohort_subset:
        pairs, dataset_manifest = coco_trajectory(paths, verify_all=True, limit=limit, progress=progress)
    else:
        from .evaluation_datasets import custom_coco_trajectory
        pairs, dataset_manifest = custom_coco_trajectory(paths, limit=limit, progress=progress)
    work = pairs
    uses_fixed_cohorts = mode == "formal" or fixed_cohort_subset
    if uses_fixed_cohorts:
        cohorts = load_coco_stage2_cohorts(getattr(paths, "_cohorts", None))
        validation = cohorts.validation if mode == "formal" else cohorts.validation[:limit]
    else:
        validation = ()
    fixed_counts = (50, 100, 200, 300, 500, 1000)
    cm_targets = (100, 200, 500)
    config = {"mode": mode, "device": str(target), "dataset_id": "coco_stage2_trajectory_v1",
        "protocol_id": "phase10a_native_ha100_detector_v1", "limit": limit,
        "fixed_cohort_subset": fixed_cohort_subset, "backend": backend,
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "native_nms_size": 4, "candidate_rule": "positive scores; geometric support before NMS on warped view",
        "ha_observations": 100, "ha_nms_size": 4, "countmatched_targets": list(cm_targets),
        "repeatability_radii_px": [1, 3], "fixed_point_counts": list(fixed_counts),
        "fixed_count_policy": "minimum of requested K and both views in this checkpoint/condition",
        "visibility_margin_px": 3, "edge8_denominator": "actual detections",
        "artificial_mask_inference_filter": False, "optimizer_updates": 0}
    calibration_rows = validation if uses_fixed_cohorts else work
    dataset = {**dataset_manifest, "fixed_pair_count": 256 if mode == "formal" or fixed_cohort_subset else None, "evaluated_pair_count": len(work),
        "validation_pair_count": len(validation),
        "calibration_image_count": len(calibration_rows),
        "calibration_view_count": 2 * len(calibration_rows),
        "calibration_scope": ("fixed validation images, clean and warped views" if mode == "formal"
                              else "isolated fixture image pair" if mode == "fixture"
                              else "fixed validation prefix" if fixed_cohort_subset
                              else "explicit custom subset")}
    if uses_fixed_cohorts:
        for filename, digest in COHORT_LOCKS.items():
            if sha256_file(paths.artifact_path(f"data/selection/phase9c/{filename}")) != digest:
                raise EvaluationError(f"fixed Edge cohort digest mismatch: {filename}")
        edge_inventory = _read_locked_edge_inventory(paths)
        dataset.update({"fixed_cohort_manifest_sha256": cohorts.manifest_sha256,
                        "calibration_rows_sha256": canonical_sha256(calibration_rows),
                        "edge_ledger_sha256": dict(COHORT_LOCKS)})
        if fixed_cohort_subset:
            edge_inventory = {group: rows[:limit] for group, rows in edge_inventory.items()}
        edge_identities = [row for members in edge_inventory.values() for row in members]
        boundary_ids = (ARTIFICIAL_CONDITIONS if mode == "formal" else
                        ("black_sweep_08", "black_frame_8", "bright_frame_8", "diagonal_hard"))
    else:
        edge_identities = [{k: row[k] for k in ("image_id", "image_sha256")} for row in work]
        boundary_ids = ("black_sweep_08", "black_frame_8", "diagonal_hard")
    expected_rows = [{"family": "trajectory", "image_id": row["image_id"],
                      "image_sha256": row["image_sha256"]} for row in work]
    expected_rows.extend({"family": "natural_edge", **item} for item in edge_identities)
    for condition in ("HA100", "Native"):
        expected_rows.extend({"family": "artificial_boundary", "condition_id": item,
                              "condition": condition, "threshold": threshold}
                             for item in boundary_ids for threshold in ARTIFICIAL_THRESHOLDS)
    run = _EvaluationRun(paths, "detector", run_id, config, checkpoint, dataset,
                         expected_rows=expected_rows)
    progress_path = run.root / "progress.jsonl"
    progress_stream = None
    hook = None
    try:
        progress_stream = progress_path.open("x", encoding="utf-8")
        artifact_progress = _DetectorProgress(run, progress_stream, target, {
            "calibration": len(calibration_rows), "trajectory": len(work),
            "edge": len(edge_identities), "artificial_HA100": len(boundary_ids),
            "artificial_Native": len(boundary_ids)})
        hook = model.register_forward_hook(artifact_progress.observe_forward)
        def prediction_pair(row):
            clean, warped, matrix, support = _trajectory_input(paths, row, device=target)
            transforms, seed, sequence_sha = sample_ha_sequence(row["image_id"], require_coco=(mode == "formal" or fixed_cohort_subset))
            if seed != int(row["ha_seed"]) or sequence_sha != row["homography_sequence_sha256"]:
                raise EvaluationError("COCO HA100 sequence differs from fixed cohort")
            native, ha = [], []
            for image, valid in ((clean, None), (warped, support)):
                dense = raw_score_map(model, image)
                ranked = dense if valid is None else dense.masked_fill(
                    ~torch.as_tensor(valid, device=dense.device), -1.0)
                points, scores = positive_nms_candidates(ranked)
                native.append((points.cpu().numpy(), scores.cpu().numpy()))
                points, scores, _ = _score_candidates(model, image, transforms, support=valid)
                ha.append((points, scores))
            return {"native": native, "ha100": ha}, matrix, support

        calibration_scores = {"native": [], "ha100": []}
        isolated_features = {}
        artifact_progress.phase("calibration")
        for row in progress_iter(calibration_rows, progress, "COCO detector calibration", len(calibration_rows)):
            prediction = prediction_pair(row)
            for profile, views in prediction[0].items():
                calibration_scores[profile].extend(scores for _, scores in views)
            if not uses_fixed_cohorts:
                isolated_features[row["image_id"]] = prediction
            artifact_progress.phase("calibration", row["image_id"])
        thresholds = {profile: {str(target): countmatched_threshold(scores, target)
                                for target in cm_targets} for profile, scores in calibration_scores.items()}

        measured_rows = []
        artifact_progress.phase("trajectory")
        for row in progress_iter(work, progress, "COCO detector trajectory evaluation", len(work)):
            predictions, matrix, support = (isolated_features[row["image_id"]] if not uses_fixed_cohorts
                                             else prediction_pair(row))
            measured = {"image_id": row["image_id"], "image_sha256": row["image_sha256"],
                        "homography_sha256": row["eval_homography_f32le_sha256"],
                        "ha_sequence_sha256": row["homography_sequence_sha256"]}
            for profile, ((first, scores0), (second, scores1)) in predictions.items():
                by_k, by_cm, actual_k = {}, {}, {}
                for k in fixed_counts:
                    count = min(k, len(first), len(second))
                    actual_k[str(k)] = count
                    by_k[str(k)] = paired_repeatability(first[:count], second[:count], matrix, support)
                for count_target, calibration in thresholds[profile].items():
                    cutoff = calibration["threshold_probability"]
                    by_cm[count_target] = paired_repeatability(first[scores0 >= cutoff], second[scores1 >= cutoff],
                                                          matrix, support)
                measured[f"{profile}_candidate_counts"] = [len(first), len(second)]
                measured[f"{profile}_actual_k"] = actual_k
                measured[f"{profile}_repeatability_by_k"] = by_k
                measured[f"{profile}_repeatability_by_cm"] = by_cm
            measured_rows.append(measured)
            artifact_progress.phase("trajectory", row["image_id"])
        artifact_progress.phase("edge")
        if uses_fixed_cohorts:
            frozen_edge_rows = _edge_rows(model, paths, edge_inventory,
                                         on_image=lambda image_id: artifact_progress.phase("edge", image_id),
                                         progress=progress)
            edge_rows = [{**row, "edge8_numerator": row["top1000"][0],
                          "edge8_denominator": row["top1000"][1],
                          "edge8_fraction": row["top1000"][0] / row["top1000"][1]
                              if row["top1000"][1] else 0.0,
                          "artificial_mask_applied_before_inference": False}
                         for row in frozen_edge_rows]
        else:
            edge_rows = []
            for row in progress_iter(work, progress, "COCO detector edge evaluation", len(work)):
                edge_rows.append(_detector_edge_row(model, row["path"], image_id=row["image_id"],
                                                    expected_sha256=row["image_sha256"]))
                artifact_progress.phase("edge", row["image_id"])
        artificial_rows = []
        for condition in ("HA100", "Native"):
            phase = f"artificial_{condition}"
            artifact_progress.phase(phase)
            artificial = _artificial_rows(
                model, fixture_condition_ids=boundary_ids, condition=condition,
                on_image=lambda fixture_id: artifact_progress.phase(phase, fixture_id), progress=progress)
            artificial_rows.extend({**row, "condition": condition} for row in artificial)
        def summarize_repeatability(field: str, k: int) -> dict[str, Any]:
            directions = [row[field][str(k)][direction] for row in measured_rows
                          for direction in ("clean_to_warp", "warp_to_clean")]
            return pool_direction_rows(directions)
        summary = {"status": "FIXTURE_COMPLETED" if mode == "fixture" else "COMPLETED",
            "protocol_id": config["protocol_id"], "fixture_only": mode == "fixture",
            "threshold_calibration": thresholds,
            "native_repeatability_by_k": {str(k): summarize_repeatability("native_repeatability_by_k", k)
                                          for k in fixed_counts},
            "ha100_repeatability_by_k": {str(k): summarize_repeatability("ha100_repeatability_by_k", k)
                                         for k in fixed_counts},
            "native_repeatability_by_cm": {str(k): summarize_repeatability("native_repeatability_by_cm", k)
                                           for k in cm_targets},
            "ha100_repeatability_by_cm": {str(k): summarize_repeatability("ha100_repeatability_by_cm", k)
                                          for k in cm_targets},
            "trajectory_pairs": len(measured_rows), "natural_edge_images": len(edge_rows),
            "natural_edge8_pooled_numerator": sum(row["edge8_numerator"] for row in edge_rows),
            "natural_edge8_pooled_denominator": sum(row["edge8_denominator"] for row in edge_rows),
            "artificial_boundary_rows": len(artificial_rows),
            "artificial_boundary_inference_masked": False,
            "formal_profile_unchanged": True}
        saved_rows = ([{"family": "trajectory", **row} for row in measured_rows]
                      + [{"family": "natural_edge", **row} for row in edge_rows]
                      + [{"family": "artificial_boundary", **row} for row in artificial_rows])
        return run.finish(saved_rows, summary, {"threshold_calibration": thresholds,
            "progress_sha256": sha256_file(progress_path),
            "observed_forward_batches": dict(artifact_progress.forward_batches),
            "formal_validation_calibration_completed": mode == "formal"}, progress=progress)
    except BaseException as error:
        run.fail(error); raise
    finally:
        if hook is not None:
            hook.remove()
        if progress_stream is not None:
            progress_stream.close()


def run_detector_evaluation(paths: RepositoryPaths | str | Path, *, checkpoint_path: str,
                            run_id: str, mode: str = "formal", device: str = "cpu",
                            limit: int | None = None, dataset: str = "coco",
                            split: str = "test", fixed_cohort_subset: bool = False,
                            threshold=None, nms_size=None, top_k=None, progress=None) -> dict[str, Any]:
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    _execution_mode(mode, limit, device)
    if fixed_cohort_subset and (mode != "custom" or dataset != "coco"):
        raise EvaluationError("fixed_cohort_subset requires custom COCO evaluation")
    if dataset == "shapes":
        if split not in ("validation", "test", "native120"):
            raise EvaluationError("Shapes detector split must be validation, test or native120")
        return _run_shapes_detector(paths, checkpoint_path=checkpoint_path, run_id=run_id,
            mode=mode, device=device, limit=limit, split=split, threshold=threshold, nms_size=nms_size,
            top_k=top_k, progress=progress)
    if dataset == "coco":
        if any(v is not None for v in (threshold, nms_size, top_k)):
            raise EvaluationError("COCO Native/HA100 uses fixed NMS and count-matched thresholds")
        return _run_coco_detector(paths, checkpoint_path=checkpoint_path, run_id=run_id,
            mode=mode, device=device, limit=limit, fixed_cohort_subset=fixed_cohort_subset, progress=progress)
    raise EvaluationError("Detector dataset must be shapes or coco")


__all__ = ["run_hpatches_evaluation", "run_megadepth_evaluation", "run_scannet_evaluation",
           "run_multi_topk_evaluation", "run_detector_evaluation", "TOP_K_VALUES"]


@contextmanager
def _boundary_backend(device, condition):
    if not device.startswith("cuda") or condition == "Native":
        yield device
        return
    from .training.stage2_backend import configure_stage2_backend

    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    with torch.cuda.device(0):
        try:
            target, _ = configure_stage2_backend(device)
            yield str(target)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32


def run_boundary_evaluation(paths, *, checkpoint_path, run_id, device, dataset,
                            image_root=None, limit=None, condition="both", progress=None):
    """Run the fixed Edge8 or artificial-boundary diagnostic on custom inputs."""
    paths = paths if isinstance(paths, RepositoryPaths) else RepositoryPaths(Path(paths))
    _execution_mode("custom", limit, device)
    if dataset == "boundary" and condition in ("both", "Native", "HA100"):
        with _boundary_backend(device, condition) as target:
            return _run_artificial_boundary(paths, checkpoint_path, run_id, target, limit, condition, progress)
    if dataset == "edge":
        model, checkpoint = _load_eval_model(paths, checkpoint_path, device)
        if image_root is None:
            raise EvaluationError("Edge8 requires an image directory")
        root = Path(image_root).resolve(strict=True)
        files = sorted(p for p in root.iterdir() if p.is_file()
                       and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".ppm"))
        if limit is not None:
            files = files[:limit]
        if not files or any(p.is_symlink() for p in files):
            raise EvaluationError("Edge8 requires regular image files")
        identities = [{"family": "natural_edge", "image_id": p.name, "image_sha256": sha256_file(p)}
                      for p in files]
        config = {"mode": "custom", "device": device, "protocol_id": "positive_nms8_top2000_edge8_v1",
                  "limit": limit, "optimizer_updates": 0}
        run = _EvaluationRun(paths, "detector", run_id, config,
            checkpoint, {"dataset_id": "custom_edge8", "rows_sha256": canonical_sha256(identities)},
            expected_rows=identities)
        try:
            rows = [{"family": "natural_edge", **_detector_edge_row(model, p,
                     image_id=p.name, expected_sha256=identity["image_sha256"])}
                    for p, identity in progress_iter(list(zip(files, identities)), progress,
                        "Natural edge detector evaluation", len(files))]
            numerator = sum(r["edge8_numerator"] for r in rows)
            denominator = sum(r["edge8_denominator"] for r in rows)
            return run.finish(rows, {"status": "COMPLETED", "images": len(rows),
                "edge8_numerator": numerator, "edge8_denominator": denominator,
                "edge8_fraction": numerator / denominator if denominator else 0.0}, progress=progress)
        except BaseException as error:
            run.fail(error)
            raise
    raise EvaluationError("invalid boundary dataset or condition")


def _run_artificial_boundary(paths, checkpoint_path, run_id, device, limit, condition, progress=None):
    from .training.selection import ARTIFICIAL_CONDITIONS, ARTIFICIAL_THRESHOLDS
    from .training.stage2_evaluation import _artificial_rows

    model, checkpoint = _load_eval_model(paths, checkpoint_path, device)
    ids = ARTIFICIAL_CONDITIONS[:limit] if limit is not None else ARTIFICIAL_CONDITIONS
    conditions = ("HA100", "Native") if condition == "both" else (condition,)
    expected = [{"family": "artificial_boundary", "condition_id": item,
                 "condition": profile, "threshold": threshold}
                for profile in conditions for item in ids for threshold in ARTIFICIAL_THRESHOLDS]
    config = {"mode": "custom", "device": device, "protocol_id": "phase9c_ha100_artificial_boundary_v1",
              "limit": limit, "conditions": list(conditions), "optimizer_updates": 0}
    run = _EvaluationRun(paths, "detector", run_id, config, checkpoint,
                         {"dataset_id": "synthetic_boundary_v1"}, expected_rows=expected)
    try:
        rows = [{"family": "artificial_boundary", **row, "condition": profile}
                for profile in conditions for row in _artificial_rows(
                    model, fixture_condition_ids=tuple(ids), condition=profile, progress=progress)]
        return run.finish(rows, {"status": "COMPLETED", "rows": len(rows),
            "artifact_detections": sum(r["artifact_detections"] for r in rows),
            "detections": sum(r["detections"] for r in rows)}, progress=progress)
    except BaseException as error:
        run.fail(error)
        raise
