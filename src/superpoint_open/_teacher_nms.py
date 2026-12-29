"""Stable greedy box NMS for FP32 teacher and Stage 2 selection maps."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def box_suppression_offsets(size: int) -> tuple[tuple[int, int], ...]:
    offsets = []
    for dy in range(-size, size + 1):
        for dx in range(-size, size + 1):
            intersection = max(0, size - abs(dx)) * max(0, size - abs(dy))
            if intersection / (2 * size * size - intersection) > 0.1:
                offsets.append((dy, dx))
    return tuple(offsets)


@lru_cache(maxsize=32)
def _linear_offsets(size: int, stride: int) -> np.ndarray:
    return np.asarray([dy * stride + dx for dy, dx in box_suppression_offsets(size)], dtype=np.intp)


def ranked_box_nms(score_map: np.ndarray, threshold: float, *,
                   size: int = 4, top_k: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Keep score order and row-major ties with one occupancy write per point."""
    height, width = score_map.shape
    scores = score_map.reshape(-1)
    candidates = np.flatnonzero(scores >= np.float32(threshold))
    if not len(candidates):
        return np.empty((0, 2), dtype=np.float32), scores[:0].copy()
    ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
    ys, xs = np.divmod(ordered, width)
    # Padding keeps suppression writes in bounds, including at image corners.
    stride = width + 2 * size
    occupied = np.zeros((height + 2 * size) * stride, dtype=np.bool_)
    centers = (ys + size) * stride + xs + size
    offsets = _linear_offsets(size, stride)
    kept = []
    for index, center in enumerate(centers.tolist()):
        if not occupied[center]:
            kept.append(index)
            if len(kept) == top_k:
                break
            occupied[center + offsets] = True
    points = np.stack((xs[kept], ys[kept]), axis=1).astype(np.float32)
    return points, scores[ordered[kept]]
