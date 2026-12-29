"""Photometric transforms adapted from the TF reference (MIT), intensity [0,1]."""
import cv2
import numpy as np
import torch


def photometric(image, rng, conf):
    if not conf.get("enable", False):
        return image
    value = image.squeeze(0).numpy().copy() * 255
    names = conf.get("primitives", ["random_brightness", "random_contrast", "additive_speckle_noise",
                                     "additive_gaussian_noise", "additive_shade", "motion_blur"])
    if conf.get("random_order", True):
        names = list(rng.permutation(names))
    for name in names:
        params = conf.get("params", {}).get(name, {})
        if name == "random_brightness":
            amplitude = params.get("max_abs_change", 50)
            value += rng.uniform(-amplitude, amplitude)
        elif name == "random_contrast":
            value = (value - value.mean()) * rng.uniform(*params.get("strength_range", [.5, 1.5])) + value.mean()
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
            y, x = np.mgrid[:size, :size]
            kernel *= np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * size * size / 16))
            value = cv2.filter2D(value, -1, kernel / kernel.sum())
        else:
            raise ValueError(f"Unknown photometric primitive: {name}")
        value = np.clip(value, 0, 255).astype(np.float32)
    return torch.from_numpy(value[None] / 255)
