"""Deterministic COCO pseudo-label data path for Phase 10A Border8A."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..augmentation import photometric
from ..coco import INPUT_HW
from ..cli_progress import progress_iter
from ..geometry import sample_homography, transform_points, valid_mask, warp_image
from .data import DrawSampler, _collate_rows


STAGE2_HOMOGRAPHY = {
    "translation": True, "rotation": True, "scaling": True,
    "perspective": True, "scaling_amplitude": 0.2,
    "perspective_amplitude_x": 0.2, "perspective_amplitude_y": 0.2,
    "patch_ratio": 0.85, "max_angle": 1.57, "allow_artifacts": True,
}
STAGE2_PHOTOMETRIC = {
    "enable": True, "random_order": True,
    "primitives": ["random_brightness", "random_contrast", "additive_speckle_noise",
                   "additive_gaussian_noise", "additive_shade", "motion_blur"],
    "params": {
        "random_brightness": {"max_abs_change": 50},
        "random_contrast": {"strength_range": [0.3, 1.5]},
        "additive_speckle_noise": {"prob_range": [0.0, 0.0035]},
        "additive_gaussian_noise": {"stddev_range": [0, 10]},
        "additive_shade": {"transparency_range": [-0.5, 0.5],
                            "kernel_size_range": [100, 150]},
        "motion_blur": {"max_kernel_size": 3},
    },
}


def border8_keep_points(points_xy: torch.Tensor, size_hw: tuple[int, int] = INPUT_HW) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to integer pixel centers, then discard only distances below 8px."""
    points = torch.as_tensor(points_xy, dtype=torch.float32).reshape(-1, 2)
    height, width = size_hw
    finite = (torch.isfinite(points).all(-1) & (points >= 0).all(-1)
              & (points <= points.new_tensor([width - 1, height - 1])).all(-1))
    rounded = torch.round(torch.nan_to_num(points, nan=-1e6, posinf=1e6, neginf=-1e6)).long()
    x, y = rounded[:, 0], rounded[:, 1]
    distance = torch.minimum(torch.minimum(x, y),
                             torch.minimum(width - 1 - x, height - 1 - y))
    keep = finite & (distance >= 8)
    return rounded[keep].to(torch.float32), keep


def stage2_points_to_raster(points_xy: torch.Tensor, size_hw: tuple[int, int] = INPUT_HW) -> torch.Tensor:
    """Rasterize already-rounded Border8 points over the complete 30x40 grid."""
    height, width = size_hw
    result = torch.zeros(size_hw, dtype=torch.float32)
    if points_xy.numel():
        points = points_xy.round().long()
        inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
                  & (points[:, 1] >= 0) & (points[:, 1] < height))
        points = points[inside]
        result[points[:, 1], points[:, 0]] = 1.0
    return result



class TeacherDataset(Dataset):
    """Read immutable teacher NPZ files in manifest order, using per-draw augmentation."""
    def __init__(self, image_root, labels_root, *, seed=0, cohort="custom", progress=None):
        from ..storage import sha256_file, sha256_value
        from ..coco import load_coco_stage2_cohorts
        self.image_root = Path(image_root).expanduser().absolute()
        self.labels_root = Path(labels_root).expanduser().absolute()
        self.seed = seed
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be nonnegative")
        manifest_path = self.labels_root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or self.manifest.get("status") != "COMPLETED":
            raise ValueError("teacher manifest is incomplete or unsupported")
        records = self.manifest.get("labels")
        if not isinstance(records, list) or not records or self.manifest.get("image_count") != len(records):
            raise ValueError("invalid teacher label index")
        ids = [r["image_id"] for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate teacher IDs")
        if cohort == "formal":
            fixed = load_coco_stage2_cohorts()
            if (self.manifest.get("dataset_id") != "coco_train2014_stage2_v1"
                    or ids != list(fixed.training_ids)
                    or self.manifest.get("cohort_manifest_sha256") != fixed.manifest_sha256
                    or self.manifest.get("training_id_order_sha256") != fixed.manifest["training"]["id_order_sha256"]):
                raise ValueError("teacher manifest does not match the fixed COCO split")
            self.fixed_rows = fixed.training
            self.rows = [(r["image_id"], r["relative_path"], r["image_sha256"]) for r in fixed.training]
        elif cohort == "custom":
            self.rows = [(r["image_id"], r.get("relative_path", r["image_id"] + ".jpg"
                          if self.manifest.get("dataset_id") == "coco_train2014_stage2_v1"
                          else r["image_id"]), r["input_image_sha256"]) for r in records]
        else:
            raise ValueError("cohort must be formal or custom")
        self.records = records
        self.verify_image_hash = True
        self.identities = ids
        self.identity = {"teacher_manifest_sha256": sha256_file(manifest_path),
                         "image_order_sha256": sha256_value(self.rows), "count": len(ids),
                         "cohort": cohort}
        # Validate paths before a worker is started.
        for _, image_name, _ in progress_iter(self.rows, progress, "Validating Stage 2 image paths", len(self.rows)):
            self._relative(image_name)
        for record in progress_iter(records, progress, "Validating Stage 2 teacher paths", len(records)):
            self._relative(record["file"])

    @staticmethod
    def _relative(name):
        path = Path(name)
        if not isinstance(name, str) or path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"unsafe relative path: {name}")
        return path

    def _file(self, root, name):
        path = root / self._relative(name)
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"unsafe or missing dataset file: {path}")
        return path

    def verify_all_labels(self, progress=None):
        """Check the complete teacher index before formal training."""
        from ..storage import sha256_file
        for index, (row, record) in enumerate(progress_iter(
                zip(self.rows, self.records), progress, "Verifying Stage 2 teacher labels", len(self.rows))):
            image_id, _, image_hash = row
            if hasattr(self, "fixed_rows"):
                fixed = self.fixed_rows[index]
                if (record.get("ha_seed") != int(fixed["ha_seed"])
                        or record.get("homography_sequence_sha256") != fixed["homography_sequence_sha256"]):
                    raise ValueError(f"teacher HA sequence identity differs: {image_id}")
            path = self._file(self.labels_root, record["file"])
            if sha256_file(path) != record["sha256"] or record.get("input_image_sha256") != image_hash:
                raise ValueError(f"teacher index identity differs: {image_id}")
            parent_sha = self.manifest.get("parent_weights_sha256") or self.manifest.get("parent_checkpoint", {}).get("sha256")
            calibration_sha = (self.manifest.get("calibration_sha256") or
                               self.manifest.get("calibration_receipt", {}).get("sha256"))
            backend_sha = self.manifest.get("inference_backend_sha256")
            if not all((parent_sha, calibration_sha, backend_sha)):
                raise ValueError("formal teacher lineage is incomplete")
            with np.load(path, allow_pickle=False) as archive:
                expected = {"ha_seed": int(record["ha_seed"]),
                            "homography_sequence_sha256": record["homography_sequence_sha256"],
                            "input_image_sha256": image_hash, "parent_checkpoint_sha256": parent_sha,
                            "calibration_sha256": calibration_sha, "inference_backend_sha256": backend_sha}
                if any(archive[key].item() != value for key, value in expected.items()):
                    raise ValueError(f"teacher lineage differs: {image_id}")
                points, scores = archive["points"], archive["scores"]
                if (archive["image_id"].item() != image_id or archive["coordinate_order"].item() != "xy"
                        or points.dtype != np.uint16 or points.ndim != 2 or points.shape[1] != 2
                        or scores.dtype != np.float32 or scores.shape != (len(points),)
                        or not np.isfinite(scores).all() or np.any(scores <= 0) or np.any(scores > 1)
                        or np.any(scores[:-1] < scores[1:]) or np.any(points[:, 0] >= 320)
                        or np.any(points[:, 1] >= 240) or len(points) != record["teacher_points"]
                        or not 1 <= float(archive["coverage_mean_observations"].item()) <= 100
                        or float(archive["coverage_fraction"].item()) != 1):
                    raise ValueError(f"invalid teacher content: {image_id}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, request):
        from ..coco import read_coco_stage2_image
        from ..storage import sha256_file
        from ..augmentation import photometric
        from ..geometry import sample_homography, transform_points, valid_mask, warp_image
        index, draw = request if isinstance(request, tuple) else (request, request)
        index, draw = int(index), int(draw)
        if not 0 <= index < len(self) or draw < 0:
            raise IndexError("invalid teacher sample or logical draw")
        image_id, image_name, image_hash = self.rows[index]
        path = self._file(self.image_root, image_name)
        if self.verify_image_hash and sha256_file(path) != image_hash:
            raise ValueError(f"image hash mismatch: {image_id}")
        image = read_coco_stage2_image(path)
        record = self.records[index]
        label = self._file(self.labels_root, record["file"])
        if sha256_file(label) != record["sha256"]:
            raise ValueError(f"teacher hash mismatch: {image_id}")
        with np.load(label, allow_pickle=False) as archive:
            pts, scores = archive["points"], archive["scores"]
            if (archive["image_id"].item() != image_id or archive["coordinate_order"].item() != "xy"
                    or pts.dtype != np.uint16 or pts.ndim != 2 or pts.shape[1] != 2
                    or scores.dtype != np.float32 or scores.shape != (len(pts),)
                    or not np.isfinite(scores).all() or np.any(pts[:, 0] >= 320)
                    or np.any(pts[:, 1] >= 240)):
                raise ValueError(f"invalid teacher schema: {image_id}")
            points = torch.from_numpy(pts.astype(np.float32, copy=True))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, draw, 0]))
        geometry_rng = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**63 - 1)))
        image = photometric(image, rng, STAGE2_PHOTOMETRIC)
        h = sample_homography(INPUT_HW, geometry_rng, **STAGE2_HOMOGRAPHY)
        image = warp_image(image[None], h)[0]
        points, _ = border8_keep_points(transform_points(points, h))
        valid = valid_mask(h, INPUT_HW, margin=3)[0]
        return {"image": image, "keypoint_map": stage2_points_to_raster(points),
                "valid_mask": torch.ones_like(valid), "geometric_valid_mask": valid,
                "sample_id": image_id, "draw": draw, "continuous_points": points}
