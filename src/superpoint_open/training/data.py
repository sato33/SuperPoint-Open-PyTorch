"""Phase 8A-compatible Shapes dataset, per-draw augmentation and sampler."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torch.utils.data._utils.collate import default_collate

from ..augmentation import photometric
from ..geometry import sample_homography, transform_points, valid_mask, warp_image
from ..paths import validate_relative_path
from ..shapes import SPLITS, verify_shapes_manifest
from ..storage import sha256_file


def _collate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-size tensors while preserving variable-length GT points.

    This function must stay at module scope: the formal Stage 1 DataLoader uses
    multiprocessing ``spawn``, which pickles its collate function.
    """
    continuous = [row.pop("continuous_points") for row in rows]
    batch = default_collate(rows)
    batch["continuous_points"] = continuous
    return batch


def read_grayscale_image(path: str | Path) -> torch.Tensor:
    value = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise ValueError(f"Cannot decode grayscale Shapes image: {path}")
    return torch.from_numpy(value.astype(np.float32, copy=False)[None] / 255.0)


def points_to_raster_map(points_xy: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    """Bounds are checked before ties-to-even rounding; raster duplicates collapse."""
    height, width = size_hw
    points = torch.as_tensor(points_xy, dtype=torch.float32).reshape(-1, 2)
    keep = torch.isfinite(points).all(-1)
    keep &= (points >= 0).all(-1)
    keep &= (points <= points.new_tensor([width - 1, height - 1])).all(-1)
    raster = points[keep].round().long()
    result = torch.zeros((height, width), dtype=torch.float32)
    if len(raster):
        result[raster[:, 1], raster[:, 0]] = 1.0
    return result


class ShapesDataset(Dataset):
    """Deterministic sample transforms keyed by seed and logical draw ID.

    Stage 1 deliberately returns an all-one detector supervision mask, matching
    Phase 8A.4 FullShapes. The geometric validity mask is still computed and
    retained separately for auditing; transformed GT is clipped only by the
    source path's finite image bounds before rasterization.
    """

    def __init__(self, root: str | Path, split: str, *, seed: int,
                 expected_convention: str = "half_pixel", validation_size: int | None = None,
                 augmentation: dict[str, Any] | None = None, full_supervision: bool = True,
                 expected_dataset_id: str = "synthetic_shapes_half_pixel_v1",
                 manifest: dict[str, Any] | None = None) -> None:
        if split not in SPLITS:
            raise ValueError(f"unknown Shapes split: {split}")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.root = Path(root)
        self.manifest = (verify_shapes_manifest(self.root, expected_convention=expected_convention)
                         if manifest is None else manifest)
        if self.manifest["ground_truth"]["convention"] != expected_convention:
            raise ValueError("Shapes GT resize convention mismatch")
        if self.manifest.get("dataset_id") != expected_dataset_id:
            raise ValueError("Shapes dataset identity mismatch")
        self.split, self.seed = split, seed
        self.augmentation = augmentation or {}
        self.full_supervision = full_supervision
        if type(full_supervision) is not bool:
            raise TypeError("full_supervision must be bool")
        paths = self.manifest["splits"][split]
        if split == "validation" and validation_size is not None:
            if type(validation_size) is not int or not 0 < validation_size <= len(paths):
                raise ValueError("validation_size must be within the frozen validation split")
            paths = paths[:validation_size]
        if not paths:
            raise ValueError(f"Shapes split is empty: {split}")
        self.files = [self.root / validate_relative_path(name).as_posix() for name in paths]
        self.identities = [name.removesuffix(".png") for name in paths]
        self._labels = {record["image"]: record["gt"] for record in self.manifest["files"]}

    @property
    def identity(self) -> dict[str, Any]:
        manifest_path = self.root / "manifest.json"
        return {
            "dataset_id": self.manifest["dataset_id"],
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "split": self.split,
            "split_sha256": self.manifest["split_sha256"][self.split],
            "sample_count": len(self.files),
            "gt_resize_convention": self.manifest["ground_truth"]["convention"],
        }

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, request: int | tuple[int, int]) -> dict[str, Any]:
        index, draw = request if isinstance(request, tuple) else (request, request)
        index, draw = int(index), int(draw)
        if not 0 <= index < len(self.files) or draw < 0:
            raise IndexError("invalid Shapes index or logical draw")
        split_bit = 0 if self.split == "training" else 1
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, draw, split_bit]))
        geometry_rng = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**63 - 1)))
        path = self.files[index]
        image = read_grayscale_image(path)
        label_relative = self._labels[path.relative_to(self.root).as_posix()]
        label_path = self.root / validate_relative_path(label_relative).as_posix()
        if tuple(image.shape) != (1, *self.manifest["output_size_hw"]):
            raise ValueError(f"invalid Shapes grayscale resolution in {path}")
        with np.load(label_path, allow_pickle=False) as labels:
            points_array = labels["points"]
            order = str(labels["coordinate_order"])
        if (order != "xy" or points_array.dtype != np.float32
                or points_array.ndim != 2 or points_array.shape[1] != 2
                or not np.isfinite(points_array).all()):
            raise ValueError(f"invalid xy continuous GT in {label_path}")
        points = torch.from_numpy(points_array)
        size = tuple(image.shape[-2:])
        geom_valid = torch.ones((1, *size), dtype=image.dtype)
        result: dict[str, Any] = {"image": image, "valid_mask": geom_valid,
                                  "geometric_valid_mask": geom_valid.clone(),
                                  "sample_id": self.identities[index], "draw": draw}
        homography_conf = self.augmentation.get("homography", {})
        photo_conf = self.augmentation.get("photometric", {})
        if self.split == "training" and self.augmentation.get("order") != "photometric_then_homography":
            raise ValueError("Stage 1 requires photometric then homography ordering")
        if self.split == "training" and homography_conf.get("enabled", False):
            # Phase 8A order: photo uses the draw's NumPy stream before homography
            # consumes its independent torch.Generator stream.
            image = photometric(image, rng, photo_conf)
            parameters = {key: value for key, value in homography_conf.items()
                          if key not in {"enabled", "valid_border_margin"}}
            h = sample_homography(size, geometry_rng, **parameters)
            image = warp_image(image[None], h)[0]
            points = transform_points(points, h)
            geom_valid = valid_mask(h, size, int(homography_conf.get("valid_border_margin", 2)))[0]
            result["geometric_valid_mask"] = geom_valid
        elif self.split == "training":
            image = photometric(image, rng, photo_conf)
        result["image"] = image
        result["keypoint_map"] = points_to_raster_map(points, size)
        result["continuous_points"] = points
        result["valid_mask"] = (torch.ones_like(geom_valid) if self.full_supervision else geom_valid)
        return result


class DrawSampler(Sampler[tuple[int, int]]):
    """Frozen epoch permutation with explicit logical draws and resume cursor."""

    def __init__(self, length: int, batch_size: int, start_step: int,
                 stop_step: int, seed: int) -> None:
        if min(length, batch_size) < 1 or not 0 <= start_step <= stop_step or seed < 0:
            raise ValueError("invalid DrawSampler arguments")
        self.length, self.batch_size = length, batch_size
        self.start, self.stop, self.seed = start_step * batch_size, stop_step * batch_size, seed

    def __iter__(self):
        epoch, order = None, None
        for draw in range(self.start, self.stop):
            current = draw // self.length
            if epoch != current:
                epoch = current
                order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.length)
            yield int(order[draw % self.length]), draw

    def __len__(self) -> int:
        return self.stop - self.start


def worker_init(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def training_loader(dataset: ShapesDataset, *, batch_size: int, start_step: int,
                    stop_step: int, seed: int, workers: int, prefetch_factor: int,
                    persistent_workers: bool = True, pin_memory: bool = True,
                    multiprocessing_context: str = "spawn", timeout_seconds: int = 120,
                    loader_generator_seed_offset: int = 821):
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed + loader_generator_seed_offset)
    options: dict[str, Any] = {
        "dataset": dataset, "batch_size": batch_size,
        "sampler": DrawSampler(len(dataset), batch_size, start_step, stop_step, seed),
        "generator": generator, "num_workers": workers, "pin_memory": pin_memory,
        "worker_init_fn": worker_init, "collate_fn": _collate_rows,
    }
    if workers:
        options.update(prefetch_factor=prefetch_factor, timeout=timeout_seconds,
                       persistent_workers=persistent_workers,
                       multiprocessing_context=("spawn" if multiprocessing_context == "spawn" else None))
    return DataLoader(**options), generator


def validation_loader(dataset: ShapesDataset, *, batch_size: int):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, num_workers=0,
                      shuffle=False, collate_fn=_collate_rows)
