"""Stage 1 detector objectives, copied as explicit stage-specific operations."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def full_hard_ce_65(logits: torch.Tensor, keypoint_map: torch.Tensor,
                    valid_mask: torch.Tensor) -> torch.Tensor:
    """Full 65-way CE with the Phase 8A.4 randomized within-cell target rule."""
    if logits.ndim != 4 or logits.shape[1] != 65:
        raise ValueError("logits must have shape [B,65,H/8,W/8]")
    if keypoint_map.ndim == 4 and keypoint_map.shape[1] == 1:
        keypoint_map = keypoint_map[:, 0]
    if keypoint_map.ndim != 3 or valid_mask.ndim not in (3, 4):
        raise ValueError("keypoint_map and valid_mask must be BHW or B1HW")
    if valid_mask.ndim == 3:
        valid_mask = valid_mask[:, None]
    if tuple(keypoint_map.shape) != (logits.shape[0], logits.shape[-2] * 8, logits.shape[-1] * 8):
        raise ValueError("keypoint_map resolution does not match stride-8 logits")
    if tuple(valid_mask.shape) != (logits.shape[0], 1, *keypoint_map.shape[-2:]):
        raise ValueError("valid_mask shape does not match keypoint_map")
    # Pixel-unshuffle emits channels in the same row-major 8x8 order as the
    # frozen Torch reference. Foreground targets receive 2, dustbin receives 1.
    cells = F.pixel_unshuffle(keypoint_map[:, None].float(), 8)
    labels = torch.cat((2 * cells, torch.ones_like(cells[:, :1])), 1)
    # Keep rand_like shape and RNG consumption identical, including empty cells.
    labels = (labels + torch.rand_like(labels) * 0.1).argmax(1)
    weights = F.pixel_unshuffle(valid_mask.float(), 8).prod(1)
    losses = F.cross_entropy(logits, labels, reduction="none")
    return (losses * weights).sum() / (weights > 0).sum().clamp_min(1)
