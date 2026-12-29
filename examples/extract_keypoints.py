#!/usr/bin/env python3
"""Draw SuperPoint keypoints on one color image."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from superpoint_open import load_weights
from superpoint_open.inference import extract


ROOT = Path(__file__).resolve().parents[1]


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", type=Path,
        default=ROOT / "examples/images/osaka_castle_03.jpg",
        help="input photo (default: bundled Osaka Castle photo 03)",
    )
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "models/superpoint-open_v1.pth",
        help="SuperPoint state_dict",
    )
    parser.add_argument("--output", type=Path, default=Path("keypoints.jpg"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-side", type=int, default=960)
    parser.add_argument("--max-keypoints", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--nms-size", type=int, default=8)
    args = parser.parse_args()
    if args.max_side < 1 or args.max_keypoints < 1 or args.nms_size < 0:
        parser.error("--max-side and --max-keypoints must be positive; --nms-size must be nonnegative")

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    color, gray = resized_image(args.image, args.max_side)
    model = load_weights(args.weights, device=device, expected_model_type="superpoint")
    dtype = next(model.parameters()).dtype
    tensor = torch.from_numpy(gray).to(device=device, dtype=dtype)[None, None] / 255.0
    features = extract(
        model, tensor, threshold=args.threshold, nms_size=args.nms_size,
        top_k=args.max_keypoints,
    )[0]

    result = color.copy()
    for x, y in features.keypoints.detach().cpu().numpy().round().astype(int):
        center = (int(x), int(y))
        cv2.circle(result, center, 5, (18, 18, 18), -1, cv2.LINE_AA)
        cv2.circle(result, center, 3, (0, 245, 255), -1, cv2.LINE_AA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"could not write image: {args.output}")
    print(f"{len(features.keypoints)} keypoints on {args.image} -> {args.output} ({device})")


if __name__ == "__main__":
    main()
