"""Sparse detection and descriptor extraction."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import torch
from torch.nn import functional as F

from .model import MagicPoint, SuperPoint


@dataclass(frozen=True)
class ImageROI:
    """Known valid rectangle in the input image's integer pixel grid."""

    top: int
    bottom: int
    left: int
    right: int

    def check(self, height: int, width: int) -> None:
        values = (self.top, self.bottom, self.left, self.right)
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in values):
            raise ValueError("ROI coordinates must be integers")
        if not (0 <= self.top < self.bottom <= height
                and 0 <= self.left < self.right <= width):
            raise ValueError("Invalid image ROI")


@dataclass(frozen=True)
class FeatureSet:
    """Sparse features for one image, in ``(x, y)`` pixel coordinates."""

    keypoints: torch.Tensor
    scores: torch.Tensor
    descriptors: torch.Tensor
    image_size: tuple[int, int]


def box_nms(scores: torch.Tensor, size: int = 4, threshold: float = 0.001,
            top_k: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy square-box IoU NMS; equal scores retain row-major order.

    ``size`` is the square box width used by the historical TensorFlow-style
    rule. Suppression occurs only when IoU is strictly greater than 0.1.
    ``top_k`` is applied after NMS; zero means unlimited.
    """
    if (isinstance(size, bool) or not isinstance(size, int) or size < 0
            or isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("NMS size and top_k must be nonnegative integers")
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not math.isfinite(float(threshold)) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be finite and in [0,1]")
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2:
        raise ValueError("scores must be a two-dimensional tensor")
    if not scores.is_floating_point():
        raise ValueError("scores must be floating point")
    height, width = scores.shape
    flat_scores = scores.reshape(-1)
    candidate_indices = torch.nonzero(flat_scores >= threshold).flatten()
    if not len(candidate_indices):
        return (scores.new_empty((0, 2), dtype=torch.float32),
                scores.new_empty(0))

    values = flat_scores[candidate_indices]
    order = values.argsort(descending=True, stable=True)
    if size == 0:
        indices = order[:top_k] if top_k else order
        selected = candidate_indices[indices]
        xy = torch.stack((selected.remainder(width),
                          torch.div(selected, width, rounding_mode="floor")),
                         dim=-1).to(torch.float32)
        return xy, values[indices]

    # Match the audited Phase 17 CPU bookkeeping and strict IoU comparison.
    locations = candidate_indices.detach().cpu().numpy()
    order_cpu = order.detach().cpu().numpy()
    occupied = np.zeros((height, width), dtype=np.bool_)
    accepted: list[int] = []
    offsets: list[tuple[int, int]] = []
    for dy in range(-size, size + 1):
        for dx in range(-size, size + 1):
            intersection = max(0, size - abs(dx)) * max(0, size - abs(dy))
            if intersection / (2 * size * size - intersection) > 0.1:
                offsets.append((dy, dx))
    for index in order_cpu:
        y, x = divmod(int(locations[index]), width)
        if occupied[y, x]:
            continue
        accepted.append(int(index))
        if top_k and len(accepted) >= top_k:
            break
        for dy, dx in offsets:
            yy, xx = y + dy, x + dx
            if 0 <= yy < height and 0 <= xx < width:
                occupied[yy, xx] = True
    indices = torch.tensor(accepted, device=scores.device)
    selected = candidate_indices[indices]
    xy = torch.stack((selected.remainder(width),
                      torch.div(selected, width, rounding_mode="floor")),
                     dim=-1).to(torch.float32)
    return xy, values[indices]


def _reflect_indices(coords: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if end - start == 1:
        return torch.full_like(coords, start)
    period = 2 * (end - start - 1)
    shifted = torch.remainder(coords - start, period)
    return start + torch.minimum(shifted, period - shifted)


def _forward_valid_roi(model: SuperPoint, image: torch.Tensor,
                       roi: ImageROI, halo: int = 48) -> dict[str, torch.Tensor]:
    """Reflect the invalid frame and retain the original pixel coordinate phase."""
    height, width = image.shape[-2:]
    roi.check(height, width)
    padded_h, padded_w = height + (-height) % 8, width + (-width) % 8
    yy = _reflect_indices(torch.arange(-halo, padded_h + halo, device=image.device),
                          roi.top, roi.bottom)
    xx = _reflect_indices(torch.arange(-halo, padded_w + halo, device=image.device),
                          roi.left, roi.right)
    canvas = image.index_select(-2, yy).index_select(-1, xx)
    raw = model(canvas)
    coarse_halo = halo // 8
    result = dict(raw)
    result["scores"] = raw["scores"][..., halo:halo + padded_h,
                                    halo:halo + padded_w]
    for key in ("logits", "descriptors_raw"):
        if key in raw:
            result[key] = raw[key][..., coarse_halo:coarse_halo + padded_h // 8,
                                   coarse_halo:coarse_halo + padded_w // 8]
    return result


def _scores_in_roi(scores: torch.Tensor, roi: ImageROI) -> torch.Tensor:
    height, width = scores.shape[-2:]
    roi.check(height, width)
    result = torch.full_like(scores, -torch.inf)
    result[..., roi.top:roi.bottom, roi.left:roi.right] = scores[
        ..., roi.top:roi.bottom, roi.left:roi.right]
    return result


@torch.inference_mode()
def sample_descriptors_at_points(
    coarse: torch.Tensor,
    points_xy: torch.Tensor,
    image_hw: tuple[int, int],
    *,
    valid_roi: ImageROI | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample coarse descriptors at pixel points using 3.5 pixel centers.

    Coarse vectors are channel-L2 normalized before bilinear sampling at
    ``q=(p-3.5)/8`` with zero padding and ``align_corners=False``. Sparse
    vectors are L2 normalized afterward. Both normalizations use ``eps=1e-6``.
    Invalid queries produce zero descriptors and a false validity flag.
    """
    if (not isinstance(coarse, torch.Tensor) or coarse.ndim != 4
            or coarse.shape[0] != 1):
        raise ValueError("coarse must have shape [1,C,Hc,Wc]")
    if not coarse.is_floating_point() or coarse.shape[1] < 1:
        raise ValueError("coarse must contain floating point descriptors")
    if min(coarse.shape[-2:]) < 1:
        raise ValueError("coarse spatial dimensions must be positive")
    if (not isinstance(image_hw, (tuple, list)) or len(image_hw) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in image_hw)):
        raise ValueError("image_hw must be a pair of integer (height, width) values")
    height, width = image_hw
    coarse_h, coarse_w = coarse.shape[-2:]
    if min(height, width) < 1:
        raise ValueError("image_hw dimensions must be positive")
    if not (8 * coarse_h >= height and 8 * coarse_h < height + 8
            and 8 * coarse_w >= width and 8 * coarse_w < width + 8):
        raise ValueError("coarse dimensions must match right/bottom stride-8 padding of image_hw")
    if valid_roi is not None:
        valid_roi.check(height, width)
    if not isinstance(points_xy, torch.Tensor):
        raise TypeError("points_xy must be a torch.Tensor")
    points = points_xy.to(device=coarse.device)
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("points_xy must have shape [N,2]")
    if not points.is_floating_point():
        raise ValueError("points_xy must be floating point")
    if points.shape[0] == 0:
        return (coarse.new_empty((0, coarse.shape[1])),
                torch.empty((0,), device=coarse.device, dtype=torch.bool))

    finite = torch.isfinite(points).all(dim=-1)
    valid = (finite & (points[:, 0] >= 0) & (points[:, 0] <= width - 1)
             & (points[:, 1] >= 0) & (points[:, 1] <= height - 1))
    if valid_roi is not None:
        valid &= ((points[:, 0] >= valid_roi.left) & (points[:, 0] < valid_roi.right)
                  & (points[:, 1] >= valid_roi.top) & (points[:, 1] < valid_roi.bottom))

    # align_corners=False maps grid coordinate g to q=(g+1)*N/2-0.5.
    # This grid expression implements q=(p-3.5)/8 exactly.
    safe_points = torch.where(valid[:, None], points, torch.zeros_like(points))
    safe_points = safe_points.to(dtype=coarse.dtype)
    scale = safe_points.new_tensor([8.0 * coarse_w, 8.0 * coarse_h])
    grid = (2.0 * (safe_points + 0.5) / scale - 1.0)[None, None]
    coarse_unit = F.normalize(coarse, dim=1, eps=1e-6)
    sampled = F.grid_sample(coarse_unit, grid, mode="bilinear",
                            padding_mode="zeros", align_corners=False)
    sparse = F.normalize(sampled.reshape(1, coarse.shape[1], -1),
                         dim=1, eps=1e-6)[0].T
    sparse = sparse.masked_fill(~valid[:, None], 0)
    return sparse.contiguous(), valid


def _validate_input(model: SuperPoint, image: torch.Tensor) -> None:
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a torch.Tensor")
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("image must have shape [B,1,H,W] (grayscale BCHW)")
    if min(image.shape[-2:]) < 1:
        raise ValueError("image H and W must each be positive")
    if not image.is_floating_point():
        raise ValueError("image must use a floating point dtype; normalize grayscale pixels to [0,1]")
    parameters = iter(model.parameters())
    parameter = next(parameters, None)
    if parameter is not None:
        if image.device != parameter.device:
            raise ValueError(f"image is on {image.device}, but model parameters are on {parameter.device}")
        if image.dtype != parameter.dtype:
            raise ValueError(f"image dtype is {image.dtype}, but model parameters use {parameter.dtype}")
    if image.shape[0] and (not bool(torch.isfinite(image).all())):
        raise ValueError("image values must be finite and in [0,1]")
    if image.shape[0] and (bool((image < 0).any()) or bool((image > 1).any())):
        raise ValueError("image values must be in [0,1]")


@torch.inference_mode()
def extract(model: SuperPoint, image: torch.Tensor, *,
            threshold: float = 0.001, nms_size: int = 4,
            top_k: int = 0, valid_roi: ImageROI | None = None) -> list[FeatureSet]:
    """Extract one :class:`FeatureSet` per grayscale ``[B,1,H,W]`` image.

    Inputs use floating values in ``[0,1]`` and match the model's device and
    dtype. Padding is added only at the right and bottom, and output coordinates
    refer to the original image. Calling this function puts ``model`` in eval
    mode. Keypoints are float32 by contract; scores and descriptors retain the
    model dtype and all tensors remain on the model/input device.
    """
    if (not isinstance(model, SuperPoint) or isinstance(model, MagicPoint)
            or model.detector_only):
        raise TypeError("extract requires a SuperPoint model with a descriptor head")
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not math.isfinite(float(threshold)) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be finite and in [0,1]")
    if (isinstance(nms_size, bool) or not isinstance(nms_size, int) or nms_size < 0
            or isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("nms_size and top_k must be nonnegative integers")

    _validate_input(model, image)
    height, width = image.shape[-2:]
    if valid_roi is not None:
        if not isinstance(valid_roi, ImageROI):
            raise TypeError("valid_roi must be an ImageROI")
        valid_roi.check(height, width)
    model.eval()
    if image.shape[0] == 0:
        return []

    # Preserve the model dtype even inside a caller's autocast context.
    with torch.autocast(device_type=image.device.type, enabled=False):
        padded_h, padded_w = height + (-height) % 8, width + (-width) % 8
        if valid_roi is None:
            padded = F.pad(image, (0, padded_w - width, 0, padded_h - height))
            output = model(padded)
            scores_maps = output["scores"][..., :height, :width]
        else:
            output = _forward_valid_roi(model, image, valid_roi)
            scores_maps = _scores_in_roi(output["scores"][..., :height, :width], valid_roi)

        features: list[FeatureSet] = []
        for batch_index, score_map in enumerate(scores_maps):
            keypoints, scores = box_nms(score_map, nms_size, float(threshold), top_k)
            descriptors, valid = sample_descriptors_at_points(
                output["descriptors_raw"][batch_index:batch_index + 1],
                keypoints, (height, width), valid_roi=valid_roi)
            if not bool(valid.all()):
                raise RuntimeError("NMS returned a keypoint outside the valid descriptor region")
            features.append(FeatureSet(keypoints=keypoints, scores=scores,
                                       descriptors=descriptors,
                                       image_size=(width, height)))
        return features


@dataclass(frozen=True)
class DetectionSet:
    """Pixel coordinates and scores for one image."""

    keypoints: torch.Tensor
    scores: torch.Tensor
    image_size: tuple[int, int]


@torch.inference_mode()
def detect(model: MagicPoint, image: torch.Tensor, *, threshold: float = 0.001,
           nms_size: int = 4, top_k: int = 0,
           valid_roi: ImageROI | None = None) -> list[DetectionSet]:
    """Detect points in a batch of grayscale images using a MagicPoint model."""
    if not isinstance(model, MagicPoint):
        raise TypeError("detect requires a MagicPoint model")
    if (isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not math.isfinite(float(threshold)) or not 0 <= threshold <= 1):
        raise ValueError("threshold must be finite and in [0, 1]")
    if (isinstance(nms_size, bool) or not isinstance(nms_size, int) or nms_size < 0
            or isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("nms_size and top_k must be nonnegative integers")
    _validate_input(model, image)
    height, width = image.shape[-2:]
    if valid_roi is not None:
        if not isinstance(valid_roi, ImageROI):
            raise TypeError("valid_roi must be an ImageROI")
        valid_roi.check(height, width)
    model.eval()
    if image.shape[0] == 0:
        return []
    with torch.autocast(device_type=image.device.type, enabled=False):
        if valid_roi is None:
            padded = F.pad(image, (0, (-width) % 8, 0, (-height) % 8))
            scores = model(padded)["scores"][..., :height, :width]
        else:
            scores = _forward_valid_roi(model, image, valid_roi)["scores"][..., :height, :width]
            scores = _scores_in_roi(scores, valid_roi)
        results = []
        for score_map in scores:
            points, values = box_nms(score_map, nms_size, float(threshold), top_k)
            results.append(DetectionSet(points, values, (width, height)))
        return results
