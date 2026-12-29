"""Small, protocol-aware evaluation primitives for the public package.

Evaluation-specific coordinate and sampling rules live here so they do not
change the general inference API in :mod:`superpoint_open.inference`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import valid_mask, warp_image
from .inference import box_nms


STAGE2_SELECTION_PROTOCOL_ID = "phase10a_border8_fixed_v1"
STAGE2_TRAJECTORY_PROTOCOL_ID = "phase10a_ha100_cm200_common_visible_v1"
STAGE2_EDGE_PROTOCOL_ID = "phase9c_raw_nms8_topk_edge8_v1"
STAGE2_ARTIFICIAL_PROTOCOL_ID = "phase9c_ha100_artificial_boundary_v1"
HPATCHES_PRIMARY_PROTOCOL_ID = "legacy_global_v2"
HPATCHES_CACHE_PROTOCOL_ID = "hpatches_fixed_cache_f64_v1"
POSE_PROTOCOL_ID = "pose_depth_exact_pixel_center_v3_20261122"
MULTI_TOPK_PROTOCOL_ID = "standard_multi_topk_v1"


class EvaluationError(ValueError):
    """An evaluation input, metric row, or artifact identity is invalid."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_gray_u8(path: str | Path, *, expected_sha256: str | None = None) -> np.ndarray:
    """Decode one regular image file and optionally enforce its frozen digest."""
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise EvaluationError(f"evaluation image is not a regular file: {target}")
    digest = sha256_file(target)
    if expected_sha256 is not None and digest != expected_sha256:
        raise EvaluationError(f"evaluation image SHA256 mismatch: {target.name}")
    image = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise EvaluationError(f"could not decode grayscale evaluation image: {target}")
    return image


def resize_gray_long_edge(image: np.ndarray, long_edge: int = 640) -> tuple[np.ndarray, tuple[float, float]]:
    """Use the frozen pose evaluator's rounded long-edge resize and OpenCV sampling."""
    value = np.asarray(image)
    if value.ndim != 2 or value.dtype != np.uint8 or long_edge <= 0:
        raise EvaluationError("resize input must be grayscale uint8 and long_edge positive")
    height, width = value.shape
    scale = long_edge / max(height, width)
    out_h = max(1, int(round(height * scale)))
    out_w = max(1, int(round(width * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(value, (out_w, out_h), interpolation=interpolation)
    return resized, (out_w / width, out_h / height)


@torch.inference_mode()
def raw_score_map(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Return a full-resolution FP32 detector map, padding only right/bottom."""
    if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[:2] != (1, 1)
            or not image.is_floating_point() or min(image.shape[-2:]) < 8):
        raise EvaluationError("raw detector input must be one floating grayscale BCHW image")
    height, width = map(int, image.shape[-2:])
    padded_h, padded_w = height + (-height) % 8, width + (-width) % 8
    padded = F.pad(image, (0, padded_w - width, 0, padded_h - height))
    previous = model.training
    model.eval()
    try:
        scores = model(padded.contiguous(memory_format=torch.channels_last))["scores"].float()
    finally:
        model.train(previous)
    if scores.shape != (1, padded_h, padded_w) or not bool(torch.isfinite(scores).all()):
        raise EvaluationError("model produced an invalid dense detector map")
    return scores[0, :height, :width].contiguous()


def ranked_points(score_map: torch.Tensor, *, nms_size: int, threshold: float = 0.0,
                  top_k: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return stable row-major score-ranked detections in continuous (x,y) order."""
    points, scores = box_nms(score_map, size=nms_size, threshold=threshold, top_k=top_k)
    xy = points.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1, 2)
    values = scores.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
    if len(xy) != len(values) or not np.isfinite(xy).all() or not np.isfinite(values).all():
        raise EvaluationError("NMS produced invalid point or score arrays")
    return xy, values


def mask_points(points_xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Test rounded integer pixel coordinates against a Boolean support mask."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    support = np.asarray(mask, dtype=bool)
    if support.ndim != 2:
        raise EvaluationError("support mask must be a two-dimensional array")
    result = np.zeros(len(points), dtype=bool)
    if not len(points):
        return result
    h, w = support.shape
    xy = np.rint(points).astype(np.int64)
    inside = (np.isfinite(points).all(1) & (xy[:, 0] >= 0) & (xy[:, 0] < w)
              & (xy[:, 1] >= 0) & (xy[:, 1] < h))
    index = np.flatnonzero(inside)
    result[index] = support[xy[index, 1], xy[index, 0]]
    return result


def project_xy(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Project points using an FP64 homography; invalid denominators become NaN."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise EvaluationError("homography must be a finite 3x3 matrix")
    if not len(points):
        return points.copy()
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]
    valid = np.isfinite(mapped).all(1) & (np.abs(denominator) > 1e-12)
    out = np.full((len(points), 2), np.nan, dtype=np.float64)
    out[valid] = mapped[valid, :2] / denominator[valid, None]
    return out


def directional_repeatability(query_xy: np.ndarray, target_xy: np.ndarray,
                              transform: np.ndarray, query_support: np.ndarray,
                              target_support: np.ndarray, *, max_error_px: float = 5.0,
                              mutual: bool = False) -> dict[str, Any]:
    """One-sided projected nearest-neighbour counts over common-visible queries."""
    query = np.asarray(query_xy, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target_xy, dtype=np.float64).reshape(-1, 2)
    qmask = np.asarray(query_support, dtype=bool)
    tmask = np.asarray(target_support, dtype=bool)
    projected = project_xy(query, transform)
    keep = mask_points(query, qmask) & mask_points(projected, tmask)
    projected_eligible = projected[keep]
    target_visible = target[mask_points(target, tmask)]
    if len(projected_eligible) and len(target_visible):
        # Cohort sizes are bounded by the protocol's count-matched 200. This
        # direct FP64 reduction avoids introducing a SciPy runtime dependency.
        squared = ((projected_eligible[:, None, :] - target_visible[None, :, :]) ** 2).sum(-1)
        nearest = squared.argmin(axis=1)
        indices = np.arange(len(nearest))
        distances = np.sqrt(squared[indices, nearest])
        if mutual:
            distances[squared.argmin(axis=0)[nearest] != indices] = np.inf
    elif len(projected_eligible):
        distances = np.full(len(projected_eligible), np.inf, dtype=np.float64)
    else:
        distances = np.empty(0, dtype=np.float64)
    finite = np.isfinite(distances)
    conditional = finite & (distances <= max_error_px)
    row: dict[str, Any] = {
        "eligible": int(len(projected_eligible)),
        "target_count": int(len(target_visible)),
        "nearest_finite": int(finite.sum()),
        "error_count_le5": int(conditional.sum()),
        "error_count_le1": int(np.count_nonzero(conditional & (distances <= 1.0))),
    }
    for radius in (1.0, 3.0):
        hits = int(np.count_nonzero(distances <= radius))
        row[f"matched_{int(radius)}"] = hits
        row[f"rate_{int(radius)}"] = hits / len(projected_eligible) if len(projected_eligible) else None
    errors = distances[conditional]
    row["squared_error_sum_le5"] = float(np.dot(errors, errors))
    row["error_rmse"] = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None
    row["error_cdf_1"] = float(np.mean(errors <= 1.0)) if len(errors) else None
    return row


def paired_repeatability(clean_xy: np.ndarray, warp_xy: np.ndarray,
                         homography: np.ndarray, warp_support: np.ndarray) -> dict[str, dict[str, Any]]:
    """Return both fixed Phase 10A common-visible query directions."""
    clean_support = np.ones_like(warp_support, dtype=bool)
    inverse = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    return {
        "clean_to_warp": directional_repeatability(clean_xy, warp_xy, homography,
                                                    clean_support, warp_support),
        "warp_to_clean": directional_repeatability(warp_xy, clean_xy, inverse,
                                                   warp_support, clean_support),
    }


def pool_direction_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool numerators and denominators before computing R@K and conditional errors."""
    if not rows:
        raise EvaluationError("cannot pool an empty direction list")
    result = {key: sum(int(row[key]) for row in rows)
              for key in ("eligible", "target_count", "nearest_finite", "error_count_le5",
                          "error_count_le1", "matched_1", "matched_3")}
    for radius in (1, 3):
        hits = result[f"matched_{radius}"]
        result[f"rate_{radius}"] = hits / result["eligible"] if result["eligible"] else None
    sq = sum(float(row["squared_error_sum_le5"]) for row in rows)
    result["squared_error_sum_le5"] = sq
    result["error_rmse"] = (math.sqrt(sq / result["error_count_le5"])
                            if result["error_count_le5"] else None)
    result["error_cdf_1"] = (result["error_count_le1"] / result["error_count_le5"]
                              if result["error_count_le5"] else None)
    return result


def bidirectional_homography_metrics(clean_xy: np.ndarray, warped_xy: np.ndarray,
                                     homography: np.ndarray, clean_support: np.ndarray,
                                     warped_support: np.ndarray, *, max_error_px: float = 3.0
                                     ) -> dict[str, Any]:
    """Frozen Stage 3 H64 metric with mutual NN and an equal-weight image RMSE input."""
    matrix = np.asarray(homography, dtype=np.float64)
    forward = directional_repeatability(clean_xy, warped_xy, matrix, clean_support,
                                        warped_support, max_error_px=max_error_px, mutual=True)
    reverse = directional_repeatability(warped_xy, clean_xy, np.linalg.inv(matrix),
                                        warped_support, clean_support,
                                        max_error_px=max_error_px, mutual=True)
    for row in (forward, reverse):
        row["error_count_le3"] = row.pop("error_count_le5")
        row["squared_error_sum_le3"] = row.pop("squared_error_sum_le5")
    eligible = forward["eligible"] + reverse["eligible"]
    matched1 = forward["matched_1"] + reverse["matched_1"]
    matched3 = forward["matched_3"] + reverse["matched_3"]
    error_count = forward["error_count_le3"] + reverse["error_count_le3"]
    squared_error = forward["squared_error_sum_le3"] + reverse["squared_error_sum_le3"]
    return {"forward": forward, "reverse": reverse, "eligible": eligible,
            "matched_1": matched1, "matched_3": matched3,
            "r1": matched1 / eligible if eligible else 0.0,
            "r3": matched3 / eligible if eligible else 0.0,
            "error_count_le3": error_count, "squared_error_sum_le3": squared_error,
            "image_rmse": math.sqrt(squared_error / error_count) if error_count else None}


def equal_weight_image_rmse_mean(image_rmses: Iterable[float | None]) -> float:
    """Average successful-image RMSE values equally, matching the Stage 3 H64 gate."""
    values = [float(value) for value in image_rmses if value is not None]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise EvaluationError("per-image RMSE values must be finite and nonnegative")
    return float(np.mean(values, dtype=np.float64)) if values else math.inf


def countmatched_threshold(score_arrays: Iterable[np.ndarray], target_per_view: int = 200) -> dict[str, Any]:
    """Frozen inclusive FP32 global threshold used to match a mean count per view."""
    arrays = [np.asarray(scores, dtype=np.float32).reshape(-1) for scores in score_arrays]
    if target_per_view < 0 or any(not np.isfinite(row).all() for row in arrays):
        raise EvaluationError("count-matched score arrays or target count are invalid")
    all_scores = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)
    target_total = int(target_per_view) * len(arrays)
    if not len(all_scores):
        threshold = 1.0
    elif target_total <= 0:
        threshold = float(np.nextafter(all_scores.max(), np.float32(np.inf)))
    elif target_total >= len(all_scores):
        threshold = 0.0
    else:
        score_at = np.sort(all_scores)[-target_total]
        candidates = (float(score_at), float(np.nextafter(score_at, np.float32(np.inf))))
        def gap(value: float) -> tuple[int, float, int]:
            actual = sum(int(np.count_nonzero(scores >= value)) for scores in arrays)
            return abs(actual - target_total), -value, actual
        threshold = min(candidates, key=gap)
    counts = [int(np.count_nonzero(scores >= threshold)) for scores in arrays]
    return {"threshold_probability": float(threshold), "target_mean_count_per_view": target_per_view,
            "actual_total_count": int(sum(counts)), "target_total_count": target_total,
            "counts_per_view": counts,
            "achieved_mean_count_per_view": float(np.mean(counts)) if counts else 0.0,
            "tie_rule": "include all FP32 score ties; choose closest total count then higher threshold"}


def sample_hpatches_legacy_descriptors(raw: torch.Tensor, points_xy: torch.Tensor) -> torch.Tensor:
    """Sample the frozen HPatches `ml_demo_align_false` profile.

    This historical mapping is separate from general inference's 3.5-center
    sampler and Pose v3's exact pixel-center sampler.
    """
    if raw.ndim != 4 or raw.shape[0] != 1 or not raw.is_floating_point():
        raise EvaluationError("HPatches raw descriptors must have shape [1,C,Hc,Wc]")
    points = torch.as_tensor(points_xy, dtype=raw.dtype, device=raw.device).reshape(-1, 2)
    if not bool(torch.isfinite(points).all()):
        raise EvaluationError("HPatches sample coordinates must be finite")
    if not len(points):
        return raw.new_empty((0, raw.shape[1]))
    denominator = raw.new_tensor([raw.shape[-1] * 8 - 4.5, raw.shape[-2] * 8 - 4.5])
    if bool((denominator <= 0).any()):
        raise EvaluationError("HPatches descriptor grid is too small")
    grid = (2 * (points - 3.5) / denominator - 1).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(F.normalize(raw, dim=1, eps=1e-6), grid,
                            mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.normalize(sampled.reshape(1, raw.shape[1], -1), dim=1,
                       eps=1e-6)[0].T.contiguous()


def mutual_nearest_matches(descriptors0: np.ndarray, descriptors1: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Frozen BF L2 cross-check MNN, ordered by query then train index."""
    first = np.asarray(descriptors0, dtype=np.float32)
    second = np.asarray(descriptors1, dtype=np.float32)
    if (first.ndim != 2 or second.ndim != 2 or first.shape[1:] != second.shape[1:]
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise EvaluationError("MNN descriptor arrays must be finite NxD and MxD with the same D")
    if not len(first) or not len(second):
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(
        np.ascontiguousarray(first), np.ascontiguousarray(second))
    matches = sorted(matches, key=lambda row: (row.queryIdx, row.trainIdx))
    indices = np.asarray([(row.queryIdx, row.trainIdx) for row in matches], dtype=np.int64).reshape(-1, 2)
    distances = np.asarray([row.distance for row in matches], dtype=np.float32)
    return indices, distances


def resize_intrinsics_colmap(intrinsics: np.ndarray, scales_xy: tuple[float, float]) -> np.ndarray:
    """Scale COLMAP corner-coordinate intrinsics with the frozen Pose v3 rule."""
    sx, sy = map(float, scales_xy)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(sx, sy) <= 0:
        raise EvaluationError("COLMAP intrinsics and resize scales must be finite and valid")
    return np.diag([sx, sy, 1.0]) @ matrix


def resize_intrinsics_scannet(intrinsics: np.ndarray, resized_wh: tuple[int, int],
                              original_wh: tuple[int, int]) -> np.ndarray:
    """Apply OpenCV's half-pixel resize map to ScanNet integer-index intrinsics."""
    rw, rh = map(int, resized_wh)
    ow, oh = map(int, original_wh)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(rw, rh, ow, oh) <= 0:
        raise EvaluationError("ScanNet intrinsics and dimensions must be finite and valid")
    sx, sy = rw / ow, rh / oh
    transform = np.array([[sx, 0.0, (sx - 1.0) / 2.0],
                          [0.0, sy, (sy - 1.0) / 2.0],
                          [0.0, 0.0, 1.0]], dtype=np.float64)
    return transform @ matrix


def keypoints_to_normalized(points_xy: np.ndarray, camera: dict[str, Any],
                            convention: str) -> np.ndarray:
    """Undistort pixel points and map them to normalized camera coordinates."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    intrinsics = np.asarray(camera.get("K"), dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise EvaluationError("camera K must be a finite 3x3 matrix")
    if convention == "colmap_corner":
        points = points + 0.5
    elif convention != "integer_pixel_center":
        raise EvaluationError("pixel convention must be colmap_corner or integer_pixel_center")
    distortion = np.asarray(camera.get("dist", np.zeros(4)), dtype=np.float64)
    if not np.isfinite(distortion).all():
        raise EvaluationError("camera distortion must be finite")
    if not len(points):
        return np.empty((0, 2), dtype=np.float64)
    return cv2.undistortPoints(points.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)


def _essential_candidates(matrix: np.ndarray) -> list[np.ndarray]:
    value = np.asarray(matrix)
    if value.ndim == 2 and value.shape[1] == 3 and value.shape[0] > 3 and value.shape[0] % 3 == 0:
        return list(np.split(value, len(value) // 3))
    if value.ndim == 2 and value.shape[0] == 3 and value.shape[1] > 3 and value.shape[1] % 3 == 0:
        return [value[:, index:index + 3] for index in range(0, value.shape[1], 3)]
    return [value]


def estimate_pose_v3(points0_xy: np.ndarray, points1_xy: np.ndarray, camera0: dict[str, Any],
                     camera1: dict[str, Any], rotation_gt: np.ndarray, translation_gt: np.ndarray,
                     *, seed: int, convention: str = "integer_pixel_center") -> dict[str, Any]:
    """Run frozen normalized-camera Essential RANSAC and recoverPose."""
    first = np.asarray(points0_xy, dtype=np.float64).reshape(-1, 2)
    second = np.asarray(points1_xy, dtype=np.float64).reshape(-1, 2)
    if len(first) != len(second):
        raise EvaluationError("pose correspondence arrays must have matching lengths")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise EvaluationError("pose correspondences must be finite")
    rotation_gt = np.asarray(rotation_gt, dtype=np.float64)
    translation_gt = np.asarray(translation_gt, dtype=np.float64).reshape(-1)
    if (rotation_gt.shape != (3, 3) or translation_gt.shape != (3,)
            or not np.isfinite(rotation_gt).all() or not np.isfinite(translation_gt).all()):
        raise EvaluationError("ground-truth pose must contain finite R[3,3] and t[3]")
    result: dict[str, Any] = {"protocol_id": POSE_PROTOCOL_ID, "seed": int(seed),
        "input_match_count": len(first), "pose_success": False, "pose_auc_success": False,
        "pose_error_deg": float("inf"), "rotation_error_deg": float("inf"),
        "translation_error_deg": float("inf"), "essential_ransac_support": 0,
        "recover_pose_cheirality_support": 0, "ransac_inliers": 0, "ransac_inlier_rate": 0.0,
        "recover_pose_return_arity": 5, "recover_pose_distance_thresh": 1e9,
        "failure_reason": "insufficient_matches"}
    if len(first) < 5:
        return result
    normalized0 = keypoints_to_normalized(first, camera0, convention)
    normalized1 = keypoints_to_normalized(second, camera1, convention)
    if not np.isfinite(normalized0).all() or not np.isfinite(normalized1).all():
        raise EvaluationError("pose camera normalization produced nonfinite points")
    focal_mean = float(np.mean([camera0["K"][0, 0], camera0["K"][1, 1],
                                camera1["K"][0, 0], camera1["K"][1, 1]]))
    if not math.isfinite(focal_mean) or focal_mean <= 0:
        raise EvaluationError("pose camera focal lengths must be finite and positive")
    cv2.setRNGSeed(int(seed) & 0x7FFFFFFF)
    try:
        essential, mask = cv2.findEssentialMat(normalized0, normalized1,
            np.eye(3, dtype=np.float64), method=cv2.RANSAC, prob=0.99999,
            threshold=1.0 / focal_mean, maxIters=1000)
    except cv2.error:
        result["failure_reason"] = "findEssentialMat_error"
        return result
    if essential is None or mask is None or not np.isfinite(essential).all():
        result["failure_reason"] = "essential_matrix_failed"
        return result
    result["essential_ransac_support"] = int(np.count_nonzero(np.asarray(mask).reshape(-1)))
    best = None
    for candidate in _essential_candidates(essential):
        if candidate.shape != (3, 3) or not np.isfinite(candidate).all():
            continue
        try:
            recovered = cv2.recoverPose(candidate.astype(np.float64), normalized0, normalized1,
                np.eye(3, dtype=np.float64), distanceThresh=1e9, mask=np.asarray(mask).copy())
        except cv2.error:
            continue
        if not isinstance(recovered, tuple) or len(recovered) != 5:
            raise EvaluationError("OpenCV recoverPose distanceThresh binding returned an invalid result")
        count, rotation, translation, pose_mask, _ = recovered
        if np.isfinite(rotation).all() and np.isfinite(translation).all() and (best is None or int(count) > best[0]):
            best = (int(count), rotation, np.asarray(translation).reshape(-1), pose_mask)
    if best is None:
        result["failure_reason"] = "recoverPose_failed"
        return result
    count, rotation, translation, pose_mask = best
    r_error = math.degrees(math.acos(float(np.clip((np.trace(rotation.T @ rotation_gt) - 1) / 2, -1, 1))))
    denom = max(float(np.linalg.norm(translation) * np.linalg.norm(translation_gt)), 1e-10)
    t_raw = math.degrees(math.acos(float(np.clip(np.dot(translation, translation_gt) / denom, -1, 1))))
    t_error = min(t_raw, 180.0 - t_raw)
    support = int(np.count_nonzero(np.asarray(pose_mask).reshape(-1)))
    success = bool(np.isfinite([r_error, t_error]).all())
    auc_success = success and count > 0 and support > 0
    result.update({"pose_success": success, "pose_auc_success": auc_success,
        "rotation_error_deg": r_error, "translation_error_deg": t_error,
        "pose_error_deg": max(r_error, t_error) if auc_success else float("inf"),
        "ransac_inliers": support, "recover_pose_cheirality_support": support,
        "ransac_inlier_rate": support / len(first),
        "failure_reason": "" if auc_success else "zero_recoverPose_inliers"})
    return result


def official_pose_auc(errors_deg: Iterable[float], thresholds: Sequence[int] = (5, 10, 20)) -> dict[int, float]:
    """Frozen threshold-integrated recall; failed pairs remain in the denominator."""
    errors = np.sort(np.asarray(list(errors_deg), dtype=np.float64))
    if not len(errors) or np.isnan(errors).any() or (errors < 0).any():
        raise EvaluationError("pose error population must be nonempty, nonnegative and not NaN")
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, (np.arange(len(errors) - 1, dtype=np.float64) + 1) / (len(errors) - 1)]
    output = {}
    for threshold in thresholds:
        if type(threshold) is not int or threshold <= 0:
            raise EvaluationError("AUC thresholds must be positive integer degrees")
        index = int(np.searchsorted(errors, threshold))
        x = np.r_[errors[:index], float(threshold)]
        y = np.r_[recall[:index], recall[index - 1]]
        output[threshold] = float(np.round(np.trapezoid(y, x=x) / threshold, 4))
    return output


def paired_pose_auc_bootstrap(errors_a: dict[int, float], errors_b: dict[int, float],
                              cluster_by_item: dict[int, str], *, replicates: int = 2000,
                              seed: int = 0) -> dict[str, Any]:
    """Paired cluster bootstrap over fixed pair identities and their grouping."""
    ids = sorted(errors_a)
    if not ids or errors_a.keys() != errors_b.keys() or errors_a.keys() != cluster_by_item.keys() or replicates < 1:
        raise EvaluationError("bootstrap requires shared pair IDs and positive replicates")
    groups: dict[str, list[int]] = {}
    for item in ids:
        groups.setdefault(str(cluster_by_item[item]), []).append(item)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    samples = {threshold: [] for threshold in (5, 10, 20)}
    for _ in range(replicates):
        picked = rng.choice(group_ids, size=len(group_ids), replace=True)
        selected = [item for group in picked for item in groups[str(group)]]
        auc_a = official_pose_auc([errors_a[item] for item in selected])
        auc_b = official_pose_auc([errors_b[item] for item in selected])
        for threshold in samples:
            samples[threshold].append(auc_a[threshold] - auc_b[threshold])
    full_a = official_pose_auc([errors_a[item] for item in ids])
    full_b = official_pose_auc([errors_b[item] for item in ids])
    return {"paired": True, "unit": "caller-provided frozen groups", "groups": len(group_ids),
        "pairs": len(ids), "replicates": replicates, "seed": seed,
        "auc_delta": {str(t): {"model_a": full_a[t], "model_b": full_b[t],
            "estimate": full_a[t] - full_b[t], "low_95": float(np.quantile(samples[t], 0.025)),
            "high_95": float(np.quantile(samples[t], 0.975))} for t in samples}}


def validate_per_image_rows(rows: Sequence[dict[str, Any]], expected_ids: Sequence[str], *,
                            id_key: str = "image_id") -> None:
    """Reject missing, duplicate, extra, or malformed per-image evaluation rows."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise EvaluationError("per-image result must be an ordered row sequence")
    ids = [row.get(id_key) if isinstance(row, dict) else None for row in rows]
    if ids != list(expected_ids) or len(ids) != len(set(ids)):
        raise EvaluationError("per-image result IDs or order differ from the fixed cohort")
    for row in rows:
        if not isinstance(row, dict):
            raise EvaluationError("per-image result contains a non-object row")
        if row.get("status", "COMPLETED") != "COMPLETED":
            raise EvaluationError("per-image result has an incomplete row")


def verify_evaluation_identity(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Fail closed when a cached evaluation key differs from its full identity."""
    if not isinstance(actual, dict) or actual != expected:
        raise EvaluationError("evaluation cache identity does not match checkpoint/dataset/protocol/source")


__all__ = [
    "EvaluationError", "STAGE2_SELECTION_PROTOCOL_ID", "STAGE2_TRAJECTORY_PROTOCOL_ID",
    "STAGE2_EDGE_PROTOCOL_ID", "STAGE2_ARTIFICIAL_PROTOCOL_ID", "HPATCHES_PRIMARY_PROTOCOL_ID",
    "HPATCHES_CACHE_PROTOCOL_ID", "POSE_PROTOCOL_ID", "MULTI_TOPK_PROTOCOL_ID", "sha256_file",
    "canonical_sha256", "load_gray_u8", "resize_gray_long_edge", "raw_score_map", "ranked_points",
    "mask_points", "project_xy", "directional_repeatability", "paired_repeatability",
    "pool_direction_rows", "countmatched_threshold", "validate_per_image_rows",
    "sample_hpatches_legacy_descriptors", "mutual_nearest_matches",
    "resize_intrinsics_colmap", "resize_intrinsics_scannet", "keypoints_to_normalized",
    "estimate_pose_v3", "official_pose_auc", "paired_pose_auc_bootstrap",
    "verify_evaluation_identity",
]
