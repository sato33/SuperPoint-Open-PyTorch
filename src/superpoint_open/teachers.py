"""CPU-capable Phase 8B-compatible MagicPoint HA100 and calibration helpers."""
from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np
import torch

from ._teacher_nms import ranked_box_nms
from .coco import HA_HOMOGRAPHY, teacher_ha_seed
from .geometry import erode_mask, pixel_grid, sample_homography, sample_pixels, transform_points
from .inference import box_nms
from .model import MagicPoint


TARGET_POINTS_PER_VIEW = 203.67578125
TARGET_POINTS_TOTAL = 52_141
LEGACY_THRESHOLD_REFERENCE = 0.01493641547858715
HA_OBSERVATIONS = 100
HA_MARGIN = 3
HA_MICROBATCH = 16
POSITIVE_FP32_FLOOR = float(np.nextafter(np.float32(0), np.float32(1)))


def sample_ha_sequence(image_id: str, *, require_coco: bool = True) -> tuple[torch.Tensor, int, str]:
    """Return the ordered 99 transform matrices and frozen Phase 8B seed."""
    seed = teacher_ha_seed(image_id, require_coco=require_coco)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    size = (240, 320)
    transforms = torch.stack([sample_homography(size, generator, **HA_HOMOGRAPHY)
                              for _ in range(HA_OBSERVATIONS - 1)])
    if transforms.dtype != torch.float32 or not bool(torch.isfinite(transforms).all()):
        raise ValueError("HA homography sequence is not finite FP32")
    digest = hashlib.sha256(transforms.numpy().tobytes(order="C")).hexdigest()
    return transforms, seed, digest


def _ha_coordinates(grid: torch.Tensor, inverse: torch.Tensor,
                    margin: int) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = grid.shape[:2]
    batch_grid = grid.reshape(1, -1, 2).expand(len(inverse), -1, -1)
    pixels = torch.nan_to_num(transform_points(batch_grid, inverse),
                              nan=-1e6, posinf=1e6, neginf=-1e6)
    magnitude = pixels.abs()
    lower = magnitude.floor()
    rounded = pixels.sign() * (lower + (magnitude - lower >= 0.5).to(pixels.dtype))
    inside = ((rounded >= 0) & (rounded < pixels.new_tensor([width, height]))).all(-1)
    mask = erode_mask(inside.reshape(-1, 1, height, width).to(pixels), margin)
    return pixels.reshape(-1, height, width, 2), mask


@torch.inference_mode()
def ha100_score_map(model: MagicPoint, image: torch.Tensor, transforms: torch.Tensor,
                    *, microbatch: int = HA_MICROBATCH, margin: int = HA_MARGIN) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ordered identity + 99-view dense FP32 HA before NMS/threshold.

    The transform matrices map source-image coordinates to the augmented view.
    Aggregation uses back-warped dense scores and per-pixel valid observation
    counts. No thresholding or NMS is applied before the average.
    """
    if image.shape != (1, 1, 240, 320) or image.dtype != torch.float32:
        raise ValueError("HA100 input must be one FP32 240x320 grayscale image")
    if transforms.shape != (99, 3, 3) or transforms.dtype != torch.float32:
        raise ValueError("HA100 requires 99 ordered FP32 homographies")
    if image.device.type not in {"cpu", "cuda"} or transforms.device != image.device:
        raise ValueError("HA100 image and transforms must share an explicit CPU or CUDA device")
    parameter = next(model.parameters(), None)
    if parameter is not None and parameter.device != image.device:
        raise ValueError("HA100 model and image must use the same explicit device")
    if image.device.type == "cuda" and (
            torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError("Stage 2 CUDA HA100 requires TF32 disabled for matmul and cuDNN")
    if torch.is_autocast_enabled(image.device.type):
        raise ValueError(f"Stage 2 {image.device.type.upper()} HA100 requires autocast disabled")
    if not bool(torch.isfinite(transforms).all()) or not bool(torch.isfinite(image).all()):
        raise ValueError("HA100 inputs must be finite")
    if not 1 <= microbatch <= 99 or margin < 0:
        raise ValueError("invalid HA100 microbatch or valid-border margin")

    previous_mode = model.training
    model.eval()
    try:
        with torch.autocast(device_type=image.device.type, enabled=False):
            identity = model(image.contiguous(memory_format=torch.channels_last))["scores"].float()[:, None]
        grid = pixel_grid(240, 320, device=image.device, dtype=image.dtype)
        total = identity.clone()
        count = torch.ones_like(identity)
        for start in range(0, len(transforms), microbatch):
            hs = transforms[start:start + microbatch]
            batch_image = image.expand(len(hs), -1, -1, -1).contiguous(memory_format=torch.channels_last)
            # Phase 8B inverts each matrix individually, including the second
            # inversion for the return grid. Rounding affects nearest masks.
            inverses = torch.stack([torch.linalg.inv_ex(h)[0] for h in hs])
            back_inverses = torch.stack([torch.linalg.inv_ex(h)[0] for h in inverses])
            forward_grid, forward_valid = _ha_coordinates(grid, inverses, margin)
            backward_grid, backward_valid = _ha_coordinates(grid, back_inverses, margin)
            views = sample_pixels(batch_image, forward_grid)
            with torch.autocast(device_type=image.device.type, enabled=False):
                dense = model(views)["scores"].float()[:, None] * forward_valid
            back = sample_pixels(dense, backward_grid)
            for offset in range(len(hs)):
                total.add_(back[offset:offset + 1] * backward_valid[offset:offset + 1])
                count.add_(backward_valid[offset:offset + 1])
        aggregate = total / count.clamp_min(1)
        if not bool(torch.isfinite(aggregate).all()):
            raise FloatingPointError("HA100 produced nonfinite dense scores")
        return aggregate[0, 0].contiguous(), count[0, 0].contiguous()
    finally:
        model.train(previous_mode)


def positive_nms_candidates(score_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply unlimited size-4 NMS to the positive dense HA score population."""
    if score_map.shape != (240, 320) or score_map.dtype != torch.float32:
        raise ValueError("HA candidate map must be FP32 240x320")
    if score_map.requires_grad and torch.is_grad_enabled():
        points, scores = box_nms(score_map, size=4, threshold=0.0, top_k=0)
        positive = scores > 0
        return points[positive], scores[positive]
    # Zero-score points come after all positive points in greedy NMS and
    # cannot suppress them. Filter them before sorting and suppression.
    points, scores = ranked_box_nms(score_map.detach().cpu().resolve_neg().numpy(), POSITIVE_FP32_FLOOR)
    return torch.from_numpy(points).to(score_map.device), torch.from_numpy(scores).to(score_map.device)


def calibrate_ha_threshold(candidate_scores: Iterable[torch.Tensor | np.ndarray], *,
                            target_points_per_view: float = TARGET_POINTS_PER_VIEW,
                            views: int = 256) -> dict[str, float | int | str]:
    """Choose the inclusive FP32 kth-score threshold over all locked views."""
    if not math.isfinite(target_points_per_view) or target_points_per_view <= 0:
        raise ValueError("target points per view must be finite and positive")
    if type(views) is not int or views < 1:
        raise ValueError("calibration requires a positive view count")
    arrays = []
    for scores in candidate_scores:
        value = np.asarray(torch.as_tensor(scores, dtype=torch.float32).cpu(), dtype=np.float32).reshape(-1)
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError("calibration candidates must be finite positive FP32 NMS scores")
        arrays.append(value)
    if len(arrays) != views:
        raise ValueError(f"calibration requires exactly {views} views, received {len(arrays)}")
    flat = np.concatenate(arrays).astype(np.float32, copy=False)
    target = target_points_per_view * views
    if not target.is_integer():
        raise ValueError("frozen calibration target must resolve to an integer candidate count")
    k = int(target)
    if not 1 <= k <= len(flat):
        raise ValueError(f"calibration has {len(flat)} candidates; cannot select kth={k}")
    # FP32 order statistics. Inclusive comparison intentionally retains every
    # score tied at the kth value, matching threshold-based generation.
    threshold = np.partition(flat, len(flat) - k)[len(flat) - k].item()
    realized = int(np.count_nonzero(flat >= np.float32(threshold)))
    greater = int(np.count_nonzero(flat > np.float32(threshold)))
    tied = int(np.count_nonzero(flat == np.float32(threshold)))
    return {
        "threshold_probability": float(np.float32(threshold)),
        "target_points_per_view": float(target_points_per_view),
        "target_total_points": k,
        "realized_total_points": realized,
        "realized_mean_points_per_view": realized / views,
        "score_population": len(flat),
        "views": views,
        "kth_rank_descending": k,
        "strictly_above_threshold": greater,
        "equal_threshold_ties": tied,
        "tie_policy": "inclusive score >= FP32 kth threshold",
        "legacy_threshold_reference_only": LEGACY_THRESHOLD_REFERENCE,
        "status": "CALIBRATED" if realized == k else "CALIBRATED_WITH_INCLUSIVE_TIES",
    }
