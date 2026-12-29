#!/usr/bin/env python3
"""Match SuperPoint descriptors in two color images and save a visualization."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from superpoint_open import load_weights
from superpoint_open.inference import extract
from superpoint_open.matching import mutual_nearest_matches


ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    "viewpoint": (
        ROOT / "examples/images/osaka_castle_01.jpg",
        ROOT / "examples/images/osaka_castle_02.jpg",
    ),
    "illumination": (
        ROOT / "examples/images/osaka_castle_03.jpg",
        ROOT / "examples/images/osaka_castle_04.jpg",
    ),
}
PAIR_IDS = {
    "viewpoint": (445454, 71646271),
    "illumination": (78617652, 184303867),
}


def resized_image(path: Path, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if color is None:
        raise FileNotFoundError(f"could not read image: {path}")
    height, width = color.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        size = (round(width * scale), round(height * scale))
        color = cv2.resize(color, size, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    return color, gray


def detect(model: torch.nn.Module, path: Path, max_side: int,
           max_keypoints: int, threshold: float, nms_size: int,
           device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    color, gray = resized_image(path, max_side)
    dtype = next(model.parameters()).dtype
    tensor = torch.from_numpy(gray).to(device=device, dtype=dtype)[None, None] / 255.0
    features = extract(
        model, tensor, threshold=threshold, nms_size=nms_size,
        top_k=max_keypoints,
    )[0]
    points = features.keypoints.detach().cpu().numpy()
    descriptors = features.descriptors.detach().cpu().numpy()
    return color, points, descriptors


def match_color(rank: int) -> tuple[int, int, int]:
    hsv = np.uint8([[[int((rank * 111.25) % 180), 230, 255]]])
    return tuple(int(value) for value in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def grid_cell(point: np.ndarray, image: np.ndarray) -> int:
    height, width = image.shape[:2]
    x = min(3, max(0, int(point[0] * 4 / width)))
    y = min(3, max(0, int(point[1] * 4 / height)))
    return y * 4 + x


def spatially_balanced_order(
    candidates: np.ndarray,
    pairs: np.ndarray,
    distances: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
    image_a: np.ndarray,
    image_b: np.ndarray,
    limit: int,
) -> list[int]:
    """Prefer low-occupancy 4x4 cells in both images, then shorter distances."""
    cells_a = [grid_cell(points_a[int(pairs[i, 0])], image_a) for i in candidates]
    cells_b = [grid_cell(points_b[int(pairs[i, 1])], image_b) for i in candidates]
    counts_a = [0] * 16
    counts_b = [0] * 16
    remaining = list(range(len(candidates)))
    selected = []
    while remaining and len(selected) < limit:
        def rank(position: int) -> tuple[float, ...]:
            cell_a, cell_b = cells_a[position], cells_b[position]
            index = int(candidates[position])
            return (
                max(counts_a[cell_a], counts_b[cell_b]),
                counts_a[cell_a] + counts_b[cell_b],
                float(distances[index]),
                int(pairs[index, 0]),
                int(pairs[index, 1]),
            )

        position = min(remaining, key=rank)
        remaining.remove(position)
        selected.append(int(candidates[position]))
        counts_a[cells_a[position]] += 1
        counts_b[cells_b[position]] += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=tuple(PAIRS), default="viewpoint")
    parser.add_argument("--image-a", type=Path, help="first input photo")
    parser.add_argument("--image-b", type=Path, help="second input photo")
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "models/superpoint-open_v1.pth",
        help="SuperPoint state_dict",
    )
    parser.add_argument("--output", type=Path, default=Path("matches.jpg"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-side", type=int, default=960)
    parser.add_argument("--max-keypoints", type=int, default=1000)
    parser.add_argument("--matches", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--nms-size", type=int, default=8)
    parser.add_argument(
        "--ransac", action=argparse.BooleanOptionalAction, default=True,
        help="filter MNN pairs with Fundamental Matrix RANSAC (default: enabled)",
    )
    args = parser.parse_args()
    if (args.max_side < 1 or args.max_keypoints < 1 or args.matches < 1
            or args.nms_size < 0):
        parser.error("--max-side, --max-keypoints, and --matches must be positive; --nms-size must be nonnegative")
    if (args.image_a is None) != (args.image_b is None):
        parser.error("provide both --image-a and --image-b, or neither")
    image_a, image_b = (args.image_a, args.image_b) if args.image_a else PAIRS[args.pair]

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_weights(args.weights, device=device, expected_model_type="superpoint")
    color_a, points_a, descriptors_a = detect(
        model, image_a, args.max_side, args.max_keypoints, args.threshold,
        args.nms_size, device,
    )
    color_b, points_b, descriptors_b = detect(
        model, image_b, args.max_side, args.max_keypoints, args.threshold,
        args.nms_size, device,
    )
    pairs, distances = mutual_nearest_matches(descriptors_a, descriptors_b)
    candidates = np.arange(len(pairs), dtype=np.int64)
    inlier_count = None
    if args.ransac:
        inlier_count = 0
        candidates = np.empty(0, dtype=np.int64)
        if len(pairs) >= 8:
            matched_a = points_a[pairs[:, 0]]
            matched_b = points_b[pairs[:, 1]]
            seed = 0
            if args.image_a is None:
                first_id, second_id = PAIR_IDS[args.pair]
                seed = (first_id * 31 + second_id) % 2147483647
            cv2.setRNGSeed(seed)
            matrix, mask = cv2.findFundamentalMat(
                matched_a, matched_b, cv2.FM_RANSAC, 1.5, 0.999, 3000,
            )
            if (matrix is not None and matrix.shape == (3, 3)
                    and np.isfinite(matrix).all() and mask is not None):
                candidates = np.flatnonzero(mask.ravel().astype(bool))
                inlier_count = len(candidates)
            else:
                candidates = np.empty(0, dtype=np.int64)
    order = spatially_balanced_order(
        candidates, pairs, distances, points_a, points_b,
        color_a, color_b, args.matches,
    )

    gap, header = 16, 96
    height = max(color_a.shape[0], color_b.shape[0])
    width = color_a.shape[1] + gap + color_b.shape[1]
    canvas = np.full((height + header, width, 3), (25, 27, 32), dtype=np.uint8)
    offset_a = (0, header + (height - color_a.shape[0]) // 2)
    offset_b = (color_a.shape[1] + gap, header + (height - color_b.shape[0]) // 2)
    for image, (x, y) in ((color_a, offset_a), (color_b, offset_b)):
        canvas[y:y + image.shape[0], x:x + image.shape[1]] = image

    geometry = (f"F-RANSAC inliers: {inlier_count}"
                if args.ransac else "F-RANSAC: off")
    cv2.putText(canvas, f"MNN: {len(pairs)} | {geometry} | showing {len(order)}",
                (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "4x4 spatial balance; distance breaks ties",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (205, 210, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Image A", (offset_a[0] + 12, header - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Image B", (offset_b[0] + 12, header - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)

    lines = canvas.copy()
    endpoints = []
    for rank, index in enumerate(order):
        i, j = (int(value) for value in pairs[index])
        point_a = (int(round(points_a[i, 0])) + offset_a[0],
                   int(round(points_a[i, 1])) + offset_a[1])
        point_b = (int(round(points_b[j, 0])) + offset_b[0],
                   int(round(points_b[j, 1])) + offset_b[1])
        color = match_color(rank)
        cv2.line(lines, point_a, point_b, color, 3, cv2.LINE_AA)
        endpoints.append((point_a, point_b, color))
    canvas = cv2.addWeighted(lines, 0.76, canvas, 0.24, 0)
    for point_a, point_b, color in endpoints:
        for point in (point_a, point_b):
            cv2.circle(canvas, point, 6, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(canvas, point, 4, color, -1, cv2.LINE_AA)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"could not write image: {args.output}")
    print(f"MNN pairs: {len(pairs)}; RANSAC inliers: {inlier_count}; "
          f"displayed: {len(order)} -> {args.output} ({device})")


if __name__ == "__main__":
    main()
