"""Frozen Phase 14C SuperPoint detector and descriptor objectives.

Stage 3 deliberately has its own entry point: its detector targets, F010
positive lattice, and shared descriptor mask differ from Stage 1 and Stage 2.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


F010_IMPLEMENTATION_ID = "float64_four_candidate_radius7p5_center3p5_v1"
F010_RADIUS_PX = 7.5
DESCRIPTOR_EPS = 1e-6
DESCRIPTOR_NEGATIVE_MARGIN = 0.2
DESCRIPTOR_POSITIVE_WEIGHT = 0.05
DESCRIPTOR_LAMBDA = 20_000.0
STRIDE = 8


def detector_cells_valid(pixel_valid: torch.Tensor) -> torch.Tensor:
    """Return the frozen all-64-pixels valid detector-cell weights."""
    if pixel_valid.ndim == 3:
        pixel_valid = pixel_valid[:, None]
    if pixel_valid.ndim != 4 or pixel_valid.shape[1] != 1:
        raise ValueError("pixel_valid must have shape [B,H,W] or [B,1,H,W]")
    if pixel_valid.shape[-2] % STRIDE or pixel_valid.shape[-1] % STRIDE:
        raise ValueError("valid-mask dimensions must be divisible by 8")
    return F.pixel_unshuffle(pixel_valid.float(), STRIDE).prod(1)


def full_hard_ce_65(logits: torch.Tensor, keypoint_map: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
    """65-way Full Hard CE over every fully-valid cell, with frozen RNG use."""
    if logits.ndim != 4 or logits.shape[1] != 65:
        raise ValueError("logits must have shape [B,65,Hc,Wc]")
    if keypoint_map.ndim == 4 and keypoint_map.shape[1] == 1:
        keypoint_map = keypoint_map[:, 0]
    if keypoint_map.ndim != 3:
        raise ValueError("keypoint_map must have shape [B,H,W]")
    expected = (logits.shape[0], logits.shape[-2] * STRIDE,
                logits.shape[-1] * STRIDE)
    if tuple(keypoint_map.shape) != expected:
        raise ValueError("keypoint_map resolution does not match detector logits")
    if valid.ndim == 3:
        valid = valid[:, None]
    if tuple(valid.shape) != (expected[0], 1, expected[1], expected[2]):
        raise ValueError("valid-mask shape does not match detector logits")

    cells = F.pixel_unshuffle(keypoint_map[:, None].float(), STRIDE)
    labels = torch.cat((2.0 * cells, torch.ones_like(cells[:, :1])), dim=1)
    # Keep a full random tensor draw, including empty cells, before argmax.
    labels = (labels + torch.rand_like(labels) * 0.1).argmax(1)
    weights = detector_cells_valid(valid)
    per_cell = F.cross_entropy(logits, labels, reduction="none")
    return (per_cell * weights).sum() / (weights > 0).sum().clamp_min(1)


def f010_positive_mask(homography: torch.Tensor,
                       source_hw: tuple[int, int],
                       target_hw: tuple[int, int]) -> torch.Tensor:
    """Build the four-candidate F010 mask with FP64 projection and distance.

    Homographies arrive as FP32 in the trainer and are promoted to FP64 before
    projection. Projected points are not clipped to image bounds: only target
    descriptor-cell indices are range checked, matching the frozen source.
    """
    if homography.ndim == 2:
        homography = homography[None]
    if homography.ndim != 3 or tuple(homography.shape[-2:]) != (3, 3):
        raise ValueError("homography must have shape [B,3,3]")
    batch = homography.shape[0]
    source_h, source_w = map(int, source_hw)
    target_h, target_w = map(int, target_hw)
    if min(source_h, source_w, target_h, target_w) < 1:
        raise ValueError("descriptor dimensions must be positive")
    device = homography.device
    dtype = torch.float64
    ys, xs = torch.meshgrid(torch.arange(source_h, device=device, dtype=dtype),
                            torch.arange(source_w, device=device, dtype=dtype),
                            indexing="ij")
    centers = torch.stack((8.0 * xs + 3.5, 8.0 * ys + 3.5,
                           torch.ones_like(xs)), dim=-1).reshape(1, -1, 3)
    projected = torch.bmm(centers.expand(batch, -1, -1),
                          homography.to(device=device, dtype=dtype).transpose(1, 2))
    denominator = projected[..., 2]
    finite = torch.isfinite(projected).all(-1) & (denominator.abs() > 1e-12)
    safe = torch.where(finite, denominator, torch.ones_like(denominator))
    xy = projected[..., :2] / safe[..., None]
    finite &= torch.isfinite(xy).all(-1)
    grid = (xy - 3.5) / 8.0
    grid = torch.where(finite[..., None], grid, torch.zeros_like(grid))
    lower = torch.floor(grid).to(torch.int64)
    result = torch.zeros((batch, source_h * source_w, target_h * target_w),
                         dtype=torch.bool, device=device)
    radius_squared = F010_RADIUS_PX ** 2
    for oy in (0, 1):
        ty = lower[..., 1] + oy
        dy = xy[..., 1] - (ty.to(dtype) * 8.0 + 3.5)
        for ox in (0, 1):
            tx = lower[..., 0] + ox
            dx = xy[..., 0] - (tx.to(dtype) * 8.0 + 3.5)
            accepted = (finite & (tx >= 0) & (tx < target_w) &
                        (ty >= 0) & (ty < target_h) &
                        ((dx.square() + dy.square()) <= radius_squared))
            target = (ty.clamp(0, target_h - 1) * target_w +
                      tx.clamp(0, target_w - 1))
            old = result.gather(2, target[..., None]).squeeze(-1)
            result.scatter_(2, target[..., None], (old | accepted)[..., None])
    return result


def f010_positive_mask_oracle(homography: torch.Tensor,
                              source_hw: tuple[int, int],
                              target_hw: tuple[int, int]) -> torch.Tensor:
    """Explicit O(N²) FP64 oracle used by fixtures, not the training path."""
    if homography.ndim == 2:
        homography = homography[None]
    batch = homography.shape[0]
    sh, sw = map(int, source_hw)
    th, tw = map(int, target_hw)
    dtype = torch.float64
    ys, xs = torch.meshgrid(torch.arange(sh, dtype=dtype, device=homography.device),
                            torch.arange(sw, dtype=dtype, device=homography.device),
                            indexing="ij")
    source = torch.stack((xs * 8.0 + 3.5, ys * 8.0 + 3.5,
                          torch.ones_like(xs)), -1).reshape(1, -1, 3)
    tys, txs = torch.meshgrid(torch.arange(th, dtype=dtype, device=homography.device),
                              torch.arange(tw, dtype=dtype, device=homography.device),
                              indexing="ij")
    target = torch.stack((txs * 8.0 + 3.5, tys * 8.0 + 3.5), -1).reshape(1, 1, -1, 2)
    matrix = homography.to(dtype)
    projected = torch.bmm(source.expand(batch, -1, -1), matrix.transpose(1, 2))
    denominator = projected[..., 2]
    finite = torch.isfinite(projected).all(-1) & (denominator.abs() > 1e-12)
    xy = projected[..., :2] / torch.where(finite, denominator,
                                          torch.ones_like(denominator))[..., None]
    finite &= torch.isfinite(xy).all(-1)
    delta = xy[:, :, None, :] - target
    return ((delta.square().sum(-1) <= F010_RADIUS_PX ** 2) & finite[:, :, None])


def descriptor_common_cells(valid0: torch.Tensor, valid1: torch.Tensor,
                            homography: torch.Tensor) -> torch.Tensor:
    """Return target-side common cells: V1 AND nearest-warpNN(V0,Hrel).

    Nearest sampling uses source-index round-half-away-from-zero, then requires
    all 64 pixels in each target 8x8 cell to be valid.
    """
    from ..geometry import warp_image

    if valid0.ndim == 3:
        valid0 = valid0[:, None]
    if valid1.ndim == 3:
        valid1 = valid1[:, None]
    if valid0.shape != valid1.shape:
        raise ValueError("view validity masks must have identical shapes")
    warped0 = warp_image(valid0.float(), homography, mode="nearest")
    common = (warped0 > 0.5) & (valid1 > 0.5)
    return detector_cells_valid(common).bool()


def descriptor_similarity(raw0: torch.Tensor, raw1: torch.Tensor) -> torch.Tensor:
    """Apply channel, row, then column L2 normalization around ReLU dot."""
    if raw0.ndim != 4 or raw1.ndim != 4 or raw0.shape != raw1.shape:
        raise ValueError("descriptor maps must have matching [B,C,Hc,Wc] shapes")
    batch, channels, height, width = raw0.shape
    a = F.normalize(raw0.flatten(2), p=2, dim=1, eps=DESCRIPTOR_EPS).transpose(1, 2)
    b = F.normalize(raw1.flatten(2), p=2, dim=1, eps=DESCRIPTOR_EPS).transpose(1, 2)
    similarity = torch.relu(torch.bmm(a, b.transpose(1, 2)))
    similarity = F.normalize(similarity, p=2, dim=2, eps=DESCRIPTOR_EPS)
    return F.normalize(similarity, p=2, dim=1, eps=DESCRIPTOR_EPS)


def descriptor_loss(raw0: torch.Tensor, raw1: torch.Tensor,
                    homography: torch.Tensor,
                    common_target_cells: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the frozen asymmetric L0 loss and its actual pair accounting."""
    if common_target_cells.ndim == 4 and common_target_cells.shape[1] == 1:
        common_target_cells = common_target_cells[:, 0]
    if common_target_cells.ndim == 3:
        common_target_cells = common_target_cells.flatten(1)
    b, _, h, w = raw0.shape
    expected_cells = (h * w)
    if common_target_cells.shape != (b, expected_cells):
        raise ValueError("common target mask does not match descriptor grid")
    mask = common_target_cells.to(device=raw0.device, dtype=torch.bool)
    similarity = descriptor_similarity(raw0, raw1)
    positives = f010_positive_mask(homography, (h, w), (h, w))
    target_mask = mask[:, None, :]
    positive_weights = positives.to(similarity.dtype)
    losses = DESCRIPTOR_POSITIVE_WEIGHT * positive_weights * (1.0 - similarity).clamp_min(0)
    losses += (1.0 - positive_weights) * (similarity - DESCRIPTOR_NEGATIVE_MARGIN).clamp_min(0)
    weighted = losses * target_mask
    positive_pairs = (positives & target_mask).sum()
    valid_targets = mask.sum()
    denominator = (expected_cells * valid_targets).clamp_min(1)
    loss = weighted.sum() / denominator.to(weighted.dtype)
    # For a wholly empty mask, keep exact zero connected to the descriptors.
    if not bool(valid_targets):
        loss = (raw0.sum() + raw1.sum()) * 0.0
    details = {
        "positive_pairs": positive_pairs,
        "negative_pairs": (expected_cells * valid_targets - positive_pairs).clamp_min(0),
        "valid_target_cells": valid_targets,
        "denominator": denominator,
    }
    return loss, details


def stage3_total_loss(logits0: torch.Tensor, logits1: torch.Tensor,
                      keypoints0: torch.Tensor, keypoints1: torch.Tensor,
                      valid0: torch.Tensor, valid1: torch.Tensor,
                      raw0: torch.Tensor, raw1: torch.Tensor,
                      homography: torch.Tensor,
                      common_target_cells: torch.Tensor | None = None
                      ) -> dict[str, torch.Tensor]:
    """Stage 3 joint objective with two separately evaluated view CEs."""
    ce0 = full_hard_ce_65(logits0, keypoints0, valid0)
    ce1 = full_hard_ce_65(logits1, keypoints1, valid1)
    if common_target_cells is None:
        common_target_cells = descriptor_common_cells(valid0, valid1, homography)
    desc, details = descriptor_loss(raw0, raw1, homography, common_target_cells)
    total = ce0 + ce1 + DESCRIPTOR_LAMBDA * desc
    return {"total": total, "detector_view0": ce0, "detector_view1": ce1,
            "descriptor": desc, **details}


__all__ = [
    "F010_IMPLEMENTATION_ID", "F010_RADIUS_PX", "DESCRIPTOR_EPS",
    "DESCRIPTOR_NEGATIVE_MARGIN", "DESCRIPTOR_POSITIVE_WEIGHT",
    "DESCRIPTOR_LAMBDA", "detector_cells_valid", "full_hard_ce_65",
    "f010_positive_mask", "f010_positive_mask_oracle",
    "descriptor_common_cells", "descriptor_similarity", "descriptor_loss",
    "stage3_total_loss",
]
