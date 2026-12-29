"""Extract features from a grayscale image and save NumPy arrays."""
import argparse

import cv2
import numpy as np
import torch

from superpoint_open import load_weights
from superpoint_open.inference import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error(f"Cannot read image {args.image}")
    image = torch.from_numpy(gray).float()[None, None].div(255).to(args.device)
    model = load_weights(args.weights, device=args.device, expected_model_type="superpoint")
    features = extract(model, image)[0]
    np.savez(args.output, keypoints=features.keypoints.cpu().numpy(),
             scores=features.scores.cpu().numpy(),
             descriptors=features.descriptors.cpu().numpy())


if __name__ == "__main__":
    main()
