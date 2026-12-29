"""Pixel-center coordinates and Stage 1 homography transforms."""
import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def resize_points_xy(points, source_hw, target_hw):
    """Resize continuous (x,y) coordinates using OpenCV's pixel centers."""
    source_h, source_w = map(float, source_hw)
    target_h, target_w = map(float, target_hw)
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Resize dimensions must be positive")
    values = np.asarray(points)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2) in (x, y) order")
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float32)
    scale = np.asarray([target_w / source_w, target_h / source_h], dtype=values.dtype)
    return (values + np.asarray(0.5, dtype=values.dtype)) * scale - np.asarray(0.5, dtype=values.dtype)

def pixel_grid(height: int, width: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                          torch.arange(width, device=device, dtype=dtype), indexing="ij")
    return torch.stack((x, y), -1)

def transform_points(points: torch.Tensor, homography: torch.Tensor) -> torch.Tensor:
    homogeneous = F.pad(points, (0, 1), value=1)
    projected = homogeneous @ homography.transpose(-1, -2)
    denominator = projected[..., 2:]
    safe = torch.where(denominator.abs() > 1e-8, denominator,
                       torch.full_like(denominator, float("nan")))
    return projected[..., :2] / safe

def sample_pixels(image: torch.Tensor, pixels: torch.Tensor, mode="bilinear", padding_mode="zeros") -> torch.Tensor:
    """Sample BCHW at a BxHxWx2 grid of source pixel coordinates."""
    height, width = image.shape[-2:]
    grid = (pixels + 0.5) / pixels.new_tensor([width, height]) * 2 - 1
    return F.grid_sample(image, grid, mode=mode, padding_mode=padding_mode,
                         align_corners=False)

def warp_image(image: torch.Tensor, homography: torch.Tensor, size=None, mode="bilinear") -> torch.Tensor:
    height, width = size or image.shape[-2:]
    if homography.ndim == 2:
        homography = homography[None]
    grid = pixel_grid(height, width, device=image.device, dtype=image.dtype)
    grid = grid.reshape(1, -1, 2).expand(image.shape[0], -1, -1)
    source = transform_points(grid, torch.linalg.inv(homography))
    source = torch.nan_to_num(source, nan=-1e6, posinf=1e6, neginf=-1e6)
    if mode == "nearest":
        # Match tf.contrib.image.transform's half-away-from-zero source index.
        magnitude = source.abs()
        lower = magnitude.floor()
        rounded = source.sign() * (lower + (magnitude - lower >= 0.5).to(source.dtype))
        source_h, source_w = image.shape[-2:]
        inside = ((rounded >= 0) & (rounded < rounded.new_tensor([source_w, source_h]))).all(-1)
        x = rounded[..., 0].clamp(0, source_w - 1).long()
        y = rounded[..., 1].clamp(0, source_h - 1).long()
        indices = (y * source_w + x)[:, None].expand(-1, image.shape[1], -1)
        values = image.flatten(2).gather(2, indices) * inside[:, None]
        return values.reshape(image.shape[0], image.shape[1], height, width)
    return sample_pixels(image, source.reshape(-1, height, width, 2), mode)

def erode_mask(mask: torch.Tensor, margin: int) -> torch.Tensor:
    if not margin:
        return mask
    size = 2 * margin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    kernel = torch.as_tensor(kernel, device=mask.device, dtype=mask.dtype)[None, None]
    # TensorFlow erosion reverses the filter before dual dilation. The reversal
    # is observable for this even-sized OpenCV ellipse kernel.
    kernel = kernel.flip((-2, -1))
    left, right = (size - 1) // 2, size // 2
    padded = F.pad(mask, (left, right, left, right), value=1)
    return (F.conv2d(padded, kernel) >= kernel.sum() - 1e-4).to(mask.dtype)

def valid_mask(homography: torch.Tensor, size, margin=0) -> torch.Tensor:
    if homography.ndim == 2:
        homography = homography[None]
    ones = homography.new_ones((len(homography), 1, *size))
    return erode_mask(warp_image(ones, homography, mode="nearest"), margin)

def _truncated_normal(generator, count, mean, std):
    if std == 0:
        return torch.full((count,), mean)
    values = torch.randn(count, generator=generator)
    invalid = values.abs() > 2
    while invalid.any():
        values[invalid] = torch.randn(int(invalid.sum()), generator=generator)
        invalid = values.abs() > 2
    return values * std + mean

def sample_homography(size, generator=None, **conf):
    """Frozen TensorFlow-style homography distributions returned as forward H."""
    def uniform(low, high):
        return low + (high - low) * torch.rand((), generator=generator)

    ratio = conf.get("patch_ratio", 0.85)
    if not 0 < ratio <= 1:
        raise ValueError("patch_ratio must be in (0, 1]")
    margin = (1 - ratio) / 2
    source = margin + torch.tensor([[0., 0.], [0., ratio], [ratio, ratio], [ratio, 0.]])
    patch = source.clone()
    artifacts = conf.get("allow_artifacts", True)
    if conf.get("perspective", True):
        ax, ay = conf.get("perspective_amplitude_x", .2), conf.get("perspective_amplitude_y", .2)
        if not artifacts:
            ax, ay = min(ax, margin), min(ay, margin)
        dy = _truncated_normal(generator, 1, 0, ay / 2)[0]
        dx = _truncated_normal(generator, 2, 0, ax / 2)
        patch += torch.stack((torch.stack((dx[0], dy)), torch.stack((dx[0], -dy)),
                              torch.stack((dx[1], dy)), torch.stack((dx[1], -dy))))

    def pick(candidates, exclude_identity=False):
        if artifacts:
            indices = torch.arange(int(exclude_identity), len(candidates))
        else:
            indices = torch.where(((candidates >= 0) & (candidates <= 1)).all((1, 2)))[0]
        if not len(indices):
            return patch
        return candidates[indices[torch.randint(len(indices), (), generator=generator)]]

    if conf.get("scaling", True):
        scales = torch.cat((torch.ones(1), _truncated_normal(
            generator, conf.get("n_scales", 5), 1, conf.get("scaling_amplitude", .2) / 2)))
        center = patch.mean(0)
        patch = pick((patch - center)[None] * scales[:, None, None] + center, True)
    if conf.get("translation", True):
        lower, upper = patch.amin(0), (1 - patch).amin(0)
        overflow = conf.get("translation_overflow", 0.) if artifacts else 0.
        patch += torch.stack([uniform(-lower[i] - overflow, upper[i] + overflow) for i in range(2)])
    if conf.get("rotation", True):
        angle = conf.get("max_angle", math.pi / 2)
        angles = torch.cat((torch.zeros(1), torch.linspace(-angle, angle, conf.get("n_angles", 25))))
        matrices = torch.stack((angles.cos(), -angles.sin(), angles.sin(), angles.cos()), -1).reshape(-1, 2, 2)
        center = patch.mean(0)
        patch = pick((patch - center)[None] @ matrices + center, True)
    dimensions = np.array([size[1], size[0]], np.float32)
    inverse = cv2.getPerspectiveTransform(source.numpy() * dimensions, patch.numpy() * dimensions)
    if not np.isfinite(inverse).all() or abs(np.linalg.det(inverse)) < 1e-10:
        return torch.eye(3)
    forward = np.linalg.inv(inverse)
    return torch.from_numpy((forward / forward[2, 2]).astype(np.float32))


def tf1_resize_bilinear(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """TensorFlow 1 ``resize_bilinear`` with ``half_pixel_centers=False``.

    COCO Stage 2 historically resized the image with this sampling grid before
    taking a center crop.  Keeping it separate from the pixel-center point
    resize avoids changing the Stage 1 half-pixel ground-truth contract.
    """
    if image.ndim != 4 or not image.is_floating_point():
        raise ValueError("image must be a floating BCHW tensor")
    height, width = map(int, size)
    if min(height, width, *image.shape[-2:]) < 1:
        raise ValueError("resize dimensions must be positive")
    grid = pixel_grid(height, width, device=image.device, dtype=image.dtype)
    grid = grid * grid.new_tensor([image.shape[-1] / width,
                                   image.shape[-2] / height])
    return sample_pixels(image, grid[None].expand(image.shape[0], -1, -1, -1),
                         padding_mode="border")

def tf1_bilinear_center_crop(image: torch.Tensor,
                             size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize to cover ``size``, crop centrally, and return its forward H.

    This reproduces the Stage 2 COCO reader's effective TF1 bilinear path.
    Input/output coordinates use ``(x, y)`` pixel centers.
    """
    if image.ndim != 4 or not image.is_floating_point():
        raise ValueError("image must be a floating BCHW tensor")
    old_h, old_w = map(int, image.shape[-2:])
    height, width = map(int, size)
    if min(old_h, old_w, height, width) < 1:
        raise ValueError("image and crop dimensions must be positive")
    scale = max(height / old_h, width / old_w)
    new_h, new_w = max(height, int(old_h * scale)), max(width, int(old_w * scale))
    top, left = (new_h - height) // 2, (new_w - width) // 2
    resized = tf1_resize_bilinear(image, (new_h, new_w))
    cropped = resized[..., top:top + height, left:left + width]
    transform = image.new_tensor([[new_w / old_w, 0, -left],
                                  [0, new_h / old_h, -top],
                                  [0, 0, 1]])
    return cropped, transform
