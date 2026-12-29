"""Stage 3 adaptive crops, paired homographies and detector target construction.

The homography sampler and its helpers adapt Glue Factory's Apache-2.0
homography.py at 2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d.
This modified version uses a fixed canvas, per-view seeds, and local matrix
normalization. See THIRD_PARTY.md and licenses/glue-factory-Apache-2.0.txt.

This module is intentionally Stage 3 specific.  The formulas and random-stream
tags are kept local so Stage 1/2 augmentation contracts cannot affect them.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import pixel_grid, transform_points, warp_image
from .stage3_loss import detector_cells_valid


OUTPUT_HW = (240, 320)
MIN_CROP_K = 80
MAX_CROP_K = 136
CROP_RNG_TAG = 0x46434743
SHIFT_RNG_TAG = 0x53485452
SHARED_TRANSLATION_VARIANT = "adaptive_crop_glue_c_shared_translation_v1"
STAGE3_GEOMETRY_ID = "adaptive_crop_glue_c_shared_translation_v1"


def adaptive_crop_k(source_hw: tuple[int, int]) -> int:
    height, width = map(int, source_hw)
    if min(height, width) <= 0:
        raise ValueError("source dimensions must be positive")
    k = min(MAX_CROP_K, height // 3, width // 4)
    if k < MIN_CROP_K:
        raise ValueError(f"decoded source {height}x{width} is below adaptive crop minimum k=80")
    return k


def adaptive_crop_origin(source_hw: tuple[int, int], seed: int, draw: int) -> tuple[int, int]:
    height, width = map(int, source_hw)
    k = adaptive_crop_k((height, width))
    crop_h, crop_w = 3 * k, 4 * k
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(draw), CROP_RNG_TAG]))
    return (int(rng.integers(0, height - crop_h + 1)),
            int(rng.integers(0, width - crop_w + 1)))


def _normalize_h(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) <= 1e-12:
        raise ValueError("homography must be finite and normalizable")
    return matrix / matrix[2, 2]


def _glue_convex(patch: np.ndarray, min_convexity: float = 0.05) -> bool:
    for i in range(4):
        x1, y1 = patch[(i - 1) % 4]
        x2, y2 = patch[i]
        x3, y3 = patch[(i + 1) % 4]
        if (x2 - x1) * (y3 - y2) - (x3 - x2) * (y2 - y1) > -min_convexity:
            return False
    return True


def _glue_center(shape: tuple[int, int], patch_shape=None) -> np.ndarray:
    if patch_shape is None:
        patch_shape = shape
    width, height = shape
    patch_w, patch_h = patch_shape
    left, bottom = int((width - patch_w) / 2), int((height - patch_h) / 2)
    right, top = int((width + patch_w) / 2), int((height + patch_h) / 2)
    return np.array([[left, bottom], [left, top], [right, top], [right, bottom]],
                    dtype=np.float64)


def _glue_h(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    def ax(p, q):
        return [p[0], p[1], 1, 0, 0, 0, -p[0] * q[0], -p[1] * q[0]]

    def ay(p, q):
        return [0, 0, 0, p[0], p[1], 1, -p[0] * q[1], -p[1] * q[1]]

    a = np.array([f(source[i], target[i]) for i in range(4) for f in (ax, ay)],
                 dtype=np.float64)
    b = np.array([target[i][j] for i in range(4) for j in range(2)], dtype=np.float64)
    return _normalize_h(np.r_[np.linalg.solve(a, b), 1].reshape(3, 3)).astype(np.float32)


def glue_h_frozen(seed: int, draw: int, view: int, *, difficulty: float = 0.70) -> np.ndarray:
    """Frozen Glue C quadrilateral sampler with seed/draw/view RNG isolation."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(draw), 1000 + int(view)]))
    shape = (320, 240)
    patch_shape = shape
    max_angle = math.pi / 4
    n_angles = 10
    min_points = _glue_center(shape, (shape[0] * (1 - difficulty),
                                      shape[1] * (1 - difficulty)))
    full = _glue_center(shape)
    target = _glue_center(patch_shape)
    scale = min_points - full
    for _ in range(10_000):
        points = full + rng.uniform(0.0, 1.0, size=(4, 2)) * scale
        if _glue_convex(points / np.array(shape), 0.05):
            break
    else:
        raise RuntimeError("Frozen Glue C convex quadrilateral rejection exceeded 10k")
    points = points - points.mean(0, keepdims=True) + min_points.mean(0, keepdims=True)
    if n_angles > 0 and difficulty > 0:
        angles = np.linspace(-max_angle * difficulty, max_angle * difficulty, n_angles)
        rng.shuffle(angles)
        rng.shuffle(angles)
        angles = np.r_[0.0, angles]
        center = points.mean(0, keepdims=True)
        rotations = np.stack((np.cos(angles), -np.sin(angles),
                              np.sin(angles), np.cos(angles)), 1).reshape(-1, 2, 2)
        rotated = np.matmul(np.tile((points - center)[None], [n_angles + 1, 1, 1]),
                            rotations) + center
        for index in range(1, n_angles):
            candidate = rotated[index] / np.array(shape)
            if np.all((candidate >= 0) & (candidate < 1)):
                points = rotated[index]
                break
    low = -points.min(0)
    high = np.array(shape) - points.max(0)
    points += rng.uniform(low, high)[None] * difficulty
    return _glue_h(points, target)


def shared_translation(seed: int, draw: int, shift_fraction: float = 0.20) -> tuple[float, float]:
    if not np.isfinite(shift_fraction) or not 0 <= shift_fraction <= 1:
        raise ValueError("shift_fraction must be finite and in [0,1]")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(draw), SHIFT_RNG_TAG]))
    ux, uy = rng.uniform(-1.0, 1.0, size=2)
    return float(ux * shift_fraction * OUTPUT_HW[1]), float(uy * shift_fraction * OUTPUT_HW[0])


def compose_stage3_pair(source_hw: tuple[int, int], seed: int, draw: int,
                        crop_origin_yx: tuple[int, int] | None = None,
                        *, shift_fraction: float = 0.20) -> dict[str, object]:
    """Compose crop, shared translation, H0/H1 and Hrel in frozen dtypes/order."""
    height, width = map(int, source_hw)
    k = adaptive_crop_k((height, width))
    crop_h, crop_w = 3 * k, 4 * k
    if crop_origin_yx is None:
        crop_origin_yx = adaptive_crop_origin((height, width), seed, draw)
    top, left = map(int, crop_origin_yx)
    if top < 0 or left < 0 or top + crop_h > height or left + crop_w > width:
        raise ValueError("adaptive crop origin falls outside decoded source")
    g0 = glue_h_frozen(seed, draw, 0).astype(np.float64)
    g1 = glue_h_frozen(seed, draw, 1).astype(np.float64)
    dx, dy = shared_translation(seed, draw, shift_fraction)
    t_inv = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]],
                     dtype=np.float64)
    view0, view1 = g0 @ t_inv, g1 @ t_inv
    scale = np.diag([80.0 / k, 80.0 / k, 1.0]).astype(np.float64)
    translation = np.array([[1.0, 0.0, -left], [0.0, 1.0, -top],
                            [0.0, 0.0, 1.0]], dtype=np.float64)
    hcrop0, hcrop1 = view0 @ scale, view1 @ scale
    h0, h1 = hcrop0 @ translation, hcrop1 @ translation
    hrel = g1 @ np.linalg.inv(g0)
    hrel /= hrel[2, 2]
    # Frozen ST20 coverage-warps receive FP32 Hcrop; absolute H and Hrel remain FP64.
    return {
        "k": k, "crop_hw": (crop_h, crop_w), "crop_origin_yx": (top, left),
        "g0": torch.from_numpy(view0.astype(np.float32)),
        "g1": torch.from_numpy(view1.astype(np.float32)),
        "scale": torch.from_numpy(scale), "translation": torch.from_numpy(translation),
        "h_crop0": torch.from_numpy(hcrop0.astype(np.float32)),
        "h_crop1": torch.from_numpy(hcrop1.astype(np.float32)),
        "h0": torch.from_numpy(h0), "h1": torch.from_numpy(h1),
        "h_rel": torch.from_numpy(hrel), "shared_dx": dx, "shared_dy": dy,
    }


def _inverse_jacobian(inv: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    u, v = uv[..., 0], uv[..., 1]
    den = inv[2, 0] * u + inv[2, 1] * v + inv[2, 2]
    nx = inv[0, 0] * u + inv[0, 1] * v + inv[0, 2]
    ny = inv[1, 0] * u + inv[1, 1] * v + inv[1, 2]
    den2 = den.square()
    return torch.stack((torch.stack(((inv[0, 0] * den - nx * inv[2, 0]) / den2,
                                     (inv[0, 1] * den - nx * inv[2, 1]) / den2), -1),
                        torch.stack(((inv[1, 0] * den - ny * inv[2, 0]) / den2,
                                     (inv[1, 1] * den - ny * inv[2, 1]) / den2), -1)), -2)


def _antialias_mapping(forward_h: torch.Tensor, output_hw: tuple[int, int]):
    height, width = output_hw
    inv = torch.linalg.inv(forward_h)
    grid = pixel_grid(height, width, device=forward_h.device, dtype=forward_h.dtype)
    raw = transform_points(grid.reshape(1, -1, 2), inv)[0]
    j = _inverse_jacobian(inv, grid)
    a, b = j[..., 0, 0], j[..., 0, 1]
    c, d = j[..., 1, 0], j[..., 1, 1]
    trace = a.square() + b.square() + c.square() + d.square()
    det = (a * d - b * c).abs()
    sigmax = torch.sqrt(((trace + torch.sqrt((trace.square() - 4 * det.square()).clamp_min(0))) / 2).clamp_min(1))
    lod = torch.log2(sigmax).clamp_min(0)
    return raw, lod, sigmax


def _support_margin(sigmax: torch.Tensor) -> int:
    level = int(math.ceil(math.log2(max(1.0, float(sigmax.max())))))
    return 2 * ((2 ** level) - 1)


def _gaussian_pyramid(image: torch.Tensor, levels: int) -> list[torch.Tensor]:
    pyramid = [image]
    for _ in range(levels):
        source = pyramid[-1]
        kernel = source.new_tensor([1, 4, 6, 4, 1]) / 16
        filt = (kernel[:, None] * kernel[None, :])[None, None]
        source = F.conv2d(F.pad(source, (2, 2, 2, 2), mode="replicate"), filt)
        pyramid.append(source[..., ::2, ::2])
    return pyramid


def _sample_pyramid(image: torch.Tensor, pyramid: list[torch.Tensor], raw: torch.Tensor,
                    lod: torch.Tensor, output_hw: tuple[int, int]) -> torch.Tensor:
    height, width = output_hw
    lod = lod.clamp_max(len(pyramid) - 1)
    outputs = []
    for level, source in enumerate(pyramid):
        coords = raw / (2 ** level)
        grid = (coords + 0.5) / coords.new_tensor([source.shape[-1], source.shape[-2]]) * 2 - 1
        outputs.append(F.grid_sample(source, grid.to(source.dtype).reshape(1, height, width, 2),
                                     mode="bilinear", padding_mode="zeros", align_corners=False))
    stack = torch.cat(outputs, dim=1)
    low = lod.floor().long().flatten()
    alpha = (lod - low.reshape(height, width)).to(image.dtype)[None, None]
    idx0 = low.reshape(1, 1, height, width).expand(1, 1, height, width)
    idx1 = (idx0 + 1).clamp_max(len(pyramid) - 1)
    return torch.gather(stack, 1, idx0) * (1 - alpha) + torch.gather(stack, 1, idx1) * alpha


def warp_antialiased_pair(image: torch.Tensor, h0: torch.Tensor, h1: torch.Tensor,
                          *, output_hw=OUTPUT_HW, return_geometry=False):
    """Frozen ``strided_pyramid_v1`` pair warp; computes one shared pyramid."""
    if image.device.type != "cpu" or image.ndim != 4 or image.shape[:2] != (1, 1):
        raise ValueError("Stage 3 CPU pair warp expects one grayscale CPU image")
    raw0, lod0, scale0 = _antialias_mapping(h0, output_hw)
    raw1, lod1, scale1 = _antialias_mapping(h1, output_hw)
    levels0, levels1 = int(math.ceil(float(lod0.max()))), int(math.ceil(float(lod1.max())))
    kernel = image.new_tensor([1, 4, 6, 4, 1]) / 16
    filt = (kernel[:, None] * kernel[None, :])[None, None]
    pyramid = [image]
    for _ in range(max(levels0, levels1)):
        padded = F.pad(pyramid[-1], (2, 2, 2, 2), mode="replicate")
        pyramid.append(F.conv2d(padded, filt, stride=2))
    view0 = _sample_pyramid(image, pyramid[:levels0 + 1], raw0, lod0, output_hw)
    view1 = _sample_pyramid(image, pyramid[:levels1 + 1], raw1, lod1, output_hw)
    if not return_geometry:
        return view0, view1
    return (view0, view1, raw0, raw1, _support_margin(scale0), _support_margin(scale1))


def erode_binary_mask_cpu(mask: torch.Tensor, margin: int) -> torch.Tensor:
    if not margin:
        return mask
    if mask.device.type != "cpu" or mask.shape[:2] != (1, 1):
        raise ValueError("Stage 3 erosion expects a single-channel CPU mask")
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("Stage 3 erosion accepts binary geometric masks only")
    size = 2 * margin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))[::-1, ::-1]
    anchor = ((size - 1) // 2, (size - 1) // 2)
    result = cv2.erode(mask[0, 0].numpy(), kernel, anchor=anchor,
                       borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return torch.from_numpy(result.copy())[None, None]


def adaptive_support_mask(raw_xy: torch.Tensor, source_hw: tuple[int, int],
                          crop_origin_yx: tuple[int, int], crop_hw: tuple[int, int],
                          margin: int) -> torch.Tensor:
    height, width = map(int, source_hw)
    crop_h, crop_w = map(int, crop_hw)
    top, left = map(int, crop_origin_yx)
    x, y = raw_xy[:, 0], raw_xy[:, 1]
    valid = torch.isfinite(raw_xy).all(-1)
    valid &= x >= max(0.0, float(left)) + float(margin)
    valid &= x <= min(width - 1.0, float(left + crop_w - 1)) - float(margin)
    valid &= y >= max(0.0, float(top)) + float(margin)
    valid &= y <= min(height - 1.0, float(top + crop_h - 1)) - float(margin)
    return valid.reshape(1, 1, *OUTPUT_HW)


def mask_keypoints_by_score(projected: torch.Tensor, scores: torch.Tensor,
                            valid: torch.Tensor, *, size=OUTPUT_HW,
                            retain_threshold: float, border_px: int = 8):
    """Apply geometric/retain/Border8 filtering before stable cell winners."""
    height, width = map(int, size)
    xy = projected.detach().cpu().numpy()
    score = scores.detach().cpu().numpy()
    vm = valid.detach().cpu().numpy()
    if vm.ndim == 3:
        vm = vm[0]
    finite = np.isfinite(xy).all(-1) & np.isfinite(score)
    inside = finite & (xy[:, 0] >= 0) & (xy[:, 0] <= width - 1)
    inside &= (xy[:, 1] >= 0) & (xy[:, 1] <= height - 1)
    rounded = np.rint(np.nan_to_num(xy)).astype(np.int64)
    inside &= (rounded[:, 0] >= 0) & (rounded[:, 0] < width)
    inside &= (rounded[:, 1] >= 0) & (rounded[:, 1] < height)
    ids = np.flatnonzero(inside)
    point_valid = np.zeros(len(xy), dtype=bool)
    if len(ids):
        point_valid[ids] = vm[rounded[ids, 1], rounded[ids, 0]] > 0.5
    # Stored scores are FP32; frozen comparison promotes them to FP64.
    score_eligible = point_valid & (score.astype(np.float64) >= float(retain_threshold))
    x, y = rounded[:, 0], rounded[:, 1]
    distance = np.minimum(np.minimum(x, y), np.minimum(width - 1 - x, height - 1 - y))
    border_keep = (distance >= int(border_px)) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    eligible = score_eligible & border_keep
    candidates = np.flatnonzero(eligible)
    if len(candidates):
        cells = (y[candidates] // 8) * (width // 8) + x[candidates] // 8
        order = np.lexsort((candidates, -score[candidates], cells))
        sorted_cells = cells[order]
        first = np.r_[True, sorted_cells[1:] != sorted_cells[:-1]]
        keep = candidates[order[first]]
    else:
        keep = np.empty(0, dtype=np.int64)
    keymap = torch.zeros((height, width), dtype=torch.float32)
    if len(keep):
        keymap[y[keep], x[keep]] = 1.0
    scoremap = scores.new_zeros((height, width))
    if len(keep):
        scoremap[y[keep], x[keep]] = scores[torch.as_tensor(keep, device=scores.device)]
    return keymap, scoremap, torch.as_tensor(keep, dtype=torch.int64), {
        "finite": int(finite.sum()), "in_bounds": int(inside.sum()),
        "pixel_valid": int((inside & point_valid).sum()),
        "retain_pass": int((inside & point_valid & (score.astype(np.float64) >= float(retain_threshold))).sum()),
        "after_border": int(eligible.sum()), "cell_winners": int(len(keep)),
    }


def geometry_valid_keypoints(projected: torch.Tensor, scores: torch.Tensor,
                             valid: torch.Tensor, *, size=OUTPUT_HW) -> torch.Tensor:
    """Return finite, in-image, pixel-valid candidates before retain/Border8."""
    height, width = map(int, size)
    xy = projected.detach().cpu().numpy()
    score = scores.detach().cpu().numpy()
    vm = valid.detach().cpu().numpy()
    if vm.ndim == 3:
        vm = vm[0]
    if xy.ndim != 2 or xy.shape[1] != 2 or score.shape != (len(xy),):
        raise ValueError("projected teacher candidates have malformed shapes")
    finite = np.isfinite(xy).all(-1) & np.isfinite(score)
    inside = finite & (xy[:, 0] >= 0) & (xy[:, 0] <= width - 1)
    inside &= (xy[:, 1] >= 0) & (xy[:, 1] <= height - 1)
    rounded = np.rint(np.nan_to_num(xy)).astype(np.int64)
    inside &= (rounded[:, 0] >= 0) & (rounded[:, 0] < width)
    inside &= (rounded[:, 1] >= 0) & (rounded[:, 1] < height)
    result = np.zeros(len(xy), dtype=bool)
    ids = np.flatnonzero(inside)
    if len(ids):
        result[ids] = vm[rounded[ids, 1], rounded[ids, 0]] > 0.5
    return torch.from_numpy(result)


def _photometric(image: torch.Tensor, rng: np.random.Generator, conf: dict) -> torch.Tensor:
    """Frozen 14C photo ops; geometry is already rendered when this runs."""
    if not conf.get("enable", False):
        return image
    value = image.squeeze(0).numpy().copy() * 255
    names = conf.get("primitives", ["random_brightness", "random_contrast",
            "additive_speckle_noise", "additive_gaussian_noise", "additive_shade", "motion_blur"])
    if conf.get("random_order", True):
        names = list(rng.permutation(names))
    for name in names:
        params = conf.get("params", {}).get(name, {})
        if name == "random_brightness":
            value += rng.uniform(-params.get("max_abs_change", 50), params.get("max_abs_change", 50))
        elif name == "random_contrast":
            mean = value.mean()
            value = (value - mean) * rng.uniform(*params.get("strength_range", [.5, 1.5])) + mean
        elif name == "additive_gaussian_noise":
            value += rng.normal(0, rng.uniform(*params.get("stddev_range", [0, 10])), value.shape)
        elif name == "additive_speckle_noise":
            prob = rng.uniform(*params.get("prob_range", [0, .0035]))
            noise = rng.random(value.shape)
            value[noise <= prob], value[noise >= 1 - prob] = 0, 255
        elif name == "additive_shade":
            mask = np.zeros(value.shape, np.uint8)
            height, width = value.shape
            dimension = min(height, width) / 4
            for _ in range(params.get("nb_ellipses", 20)):
                ax, ay = [max(1, int(max(rng.random() * dimension, dimension / 5))) for _ in range(2)]
                radius = max(ax, ay)
                center = (int(rng.integers(radius, max(radius + 1, width - radius))),
                          int(rng.integers(radius, max(radius + 1, height - radius))))
                cv2.ellipse(mask, center, (ax, ay), float(rng.uniform(0, 90)), 0, 360, 255, -1)
            transparency = rng.uniform(*params.get("transparency_range", [-.5, .5]))
            kernel = int(rng.integers(*params.get("kernel_size_range", [100, 150]))) | 1
            mask = cv2.GaussianBlur(mask.astype(np.float32), (kernel, kernel), 0)
            value *= 1 - transparency * mask / 255
        elif name == "motion_blur":
            maximum = params.get("max_kernel_size", 3)
            size = int(rng.integers(0, (maximum + 1) // 2)) * 2 + 1
            center = (size - 1) // 2
            mode = int(rng.integers(4))
            kernel = np.zeros((size, size), np.float32)
            if mode == 0:
                kernel[center, :] = 1
            elif mode == 1:
                kernel[:, center] = 1
            elif mode == 2:
                kernel = np.eye(size, dtype=np.float32)
            else:
                kernel = np.flip(np.eye(size, dtype=np.float32), 0).copy()
            yy, xx = np.mgrid[:size, :size]
            kernel *= np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * size * size / 16))
            value = cv2.filter2D(value, -1, kernel / kernel.sum())
        else:
            raise ValueError(f"Unknown photometric primitive: {name}")
        value = np.clip(value, 0, 255).astype(np.float32)
    return torch.from_numpy(value[None] / 255)


def render_stage3_pair(image: torch.Tensor, points: torch.Tensor, scores: torch.Tensor,
                       *, seed: int, draw: int, retain_threshold: float,
                       photo_config: dict, crop_origin_yx=None,
                       coverage: torch.Tensor | np.ndarray | None = None) -> dict[str, object]:
    """Render fixed draw images, H, valid masks and Border8 retain_partial GT."""
    if image.ndim == 2:
        image = image[None, None]
    elif image.ndim == 3:
        image = image[None]
    if image.device.type != "cpu" or image.shape[0:2] != (1, 1):
        raise ValueError("Stage 3 CPU fixture renderer expects one grayscale CPU image")
    image = image.float().contiguous()
    height, width = image.shape[-2:]
    if coverage is None:
        source_coverage = torch.ones((height, width), dtype=torch.float32)
    else:
        source_coverage = torch.as_tensor(coverage, dtype=torch.float32, device="cpu")
        if source_coverage.ndim == 3 and source_coverage.shape[0] == 1:
            source_coverage = source_coverage[0]
        if source_coverage.shape != (height, width) or not bool(
                ((source_coverage == 0) | (source_coverage == 1)).all()):
            raise ValueError("teacher coverage must be a binary [H,W] source mask")
    pair = compose_stage3_pair((height, width), seed, draw, crop_origin_yx)
    h0, h1 = pair["h0"], pair["h1"]
    view0, view1, raw0, raw1, margin0, margin1 = warp_antialiased_pair(
        image, h0, h1, return_geometry=True)
    support0 = adaptive_support_mask(raw0, (height, width), pair["crop_origin_yx"],
                                     pair["crop_hw"], margin0)
    support1 = adaptive_support_mask(raw1, (height, width), pair["crop_origin_yx"],
                                     pair["crop_hw"], margin1)
    view0 *= support0
    view1 *= support1
    valid0 = erode_binary_mask_cpu(support0.float(), 3)[0] * support0[0]
    valid1 = erode_binary_mask_cpu(support1.float(), 3)[0] * support1[0]

    top, left = pair["crop_origin_yx"]
    crop_h, crop_w = pair["crop_hw"]
    crop_coverage = source_coverage[top:top + crop_h, left:left + crop_w][None, None]
    hcrop0, hcrop1 = pair["h_crop0"].float(), pair["h_crop1"].float()
    valid0 *= warp_image(crop_coverage, hcrop0, size=OUTPUT_HW, mode="nearest")[0]
    valid1 *= warp_image(crop_coverage, hcrop1, size=OUTPUT_HW, mode="nearest")[0]

    points = torch.as_tensor(points, dtype=torch.float32).reshape(-1, 2)
    scores = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)
    if len(points) != len(scores):
        raise ValueError("teacher points and scores lengths differ")
    in_crop = (torch.isfinite(points).all(-1) & torch.isfinite(scores) &
               (points[:, 0] >= left) & (points[:, 0] < left + crop_w) &
               (points[:, 1] >= top) & (points[:, 1] < top + crop_h))
    raw_crop_points = points[in_crop].double()
    crop_scores = scores[in_crop]
    if len(crop_scores):
        crop_xy = points[in_crop] - points.new_tensor([left, top])
        grid = (crop_xy + 0.5) / points.new_tensor([crop_w, crop_h]) * 2 - 1
        covered = F.grid_sample(crop_coverage, grid[None, None], mode="nearest",
                                align_corners=False)[0, 0, 0] > 0.5
        crop_scores = crop_scores.masked_fill(~covered, -torch.inf)
    projected0 = transform_points(raw_crop_points, h0).float()
    projected1 = transform_points(raw_crop_points, h1).float()
    key0, scoremap0, keep0, audit0 = mask_keypoints_by_score(
        projected0, crop_scores, valid0, retain_threshold=retain_threshold, border_px=8)
    key1, scoremap1, keep1, audit1 = mask_keypoints_by_score(
        projected1, crop_scores, valid1, retain_threshold=retain_threshold, border_px=8)
    geometry_points_valid0 = geometry_valid_keypoints(projected0, crop_scores, valid0)
    geometry_points_valid1 = geometry_valid_keypoints(projected1, crop_scores, valid1)

    # The one RNG stream advances once before photo, then applies view 1 -> 0.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(draw), 0]))
    _ = int(rng.integers(2**63 - 1))
    view1_photo = _photometric(view1[0], rng, photo_config)
    view0_photo = _photometric(view0[0], rng, photo_config)
    hrel64 = pair["h_rel"]
    common_pixels = ((warp_image(valid0[None].float(), hrel64.float(), mode="nearest")[0] > 0.5)
                     & (valid1 > 0.5))
    return {
        "image": view0_photo, "warped_image": view1_photo,
        "keypoint_map": key0, "warped_keypoint_map": key1,
        "keypoint_score_map": scoremap0, "warped_keypoint_score_map": scoremap1,
        "valid_mask": valid0, "warped_valid_mask": valid1,
        "descriptor_valid_mask": common_pixels,
        "homography": hrel64.float(), "homography_fp64": hrel64,
        "retain_candidate_points": (projected0, projected1),
        "retain_candidate_scores": crop_scores,
        "retain_candidate_geometry_valid": (geometry_points_valid0, geometry_points_valid1),
        "M0": h0, "M1": h1, "homography_pair": torch.stack((h0, h1)),
        "draw": torch.tensor(int(draw), dtype=torch.int64),
        "teacher_points": torch.tensor([len(keep0), len(keep1)], dtype=torch.int64),
        "teacher_target_audit": {"view0": audit0, "view1": audit1},
        "crop_origin_yx": pair["crop_origin_yx"], "crop_hw": pair["crop_hw"],
        "shared_translation_xy": torch.tensor([pair["shared_dx"], pair["shared_dy"]], dtype=torch.float64),
        "source_hw": (height, width), "teacher_coverage_pixels": int(source_coverage.sum()),
        "geometry_id": STAGE3_GEOMETRY_ID,
    }


def stage3_pair_collate(rows: list[dict[str, object]]) -> dict[str, object]:
    """Stack fixed tensors and keep retain evidence in sample order."""
    if not rows:
        raise ValueError("cannot collate an empty Stage 3 batch")
    result: dict[str, object] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key != "retain_candidate_scores" and torch.is_tensor(values[0]):
            result[key] = torch.stack(values)
        else:
            result[key] = values
    return result


__all__ = [
    "OUTPUT_HW", "MIN_CROP_K", "MAX_CROP_K", "CROP_RNG_TAG", "SHIFT_RNG_TAG",
    "SHARED_TRANSLATION_VARIANT", "STAGE3_GEOMETRY_ID", "adaptive_crop_k",
    "adaptive_crop_origin", "glue_h_frozen", "shared_translation",
    "compose_stage3_pair", "warp_antialiased_pair", "erode_binary_mask_cpu",
    "adaptive_support_mask", "mask_keypoints_by_score", "render_stage3_pair",
    "stage3_pair_collate",
]
