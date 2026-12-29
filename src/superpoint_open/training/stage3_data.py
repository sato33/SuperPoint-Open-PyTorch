"""Frozen Stage 3 COCO split and original-image teacher pair dataset."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..coco import read_coco_grayscale
from ..cli_progress import progress_iter
from .data import DrawSampler
from .stage3_geometry import render_stage3_pair
from .stage3_teacher import Stage3TeacherError, verify_teacher_manifest


STAGE3_COHORT_MANIFEST = "configs/cohorts/coco_stage3_fixed_cohorts_v1.json"
STAGE3_COHORT_MANIFEST_SHA256 = "e4020cd770ad1b3c3a01d31f90fb0e4c8d40ab9c7f17489bf2fef3c0fd48fde9"
STAGE3_COHORT_ROWS_SHA256 = "7be32d7e955eacdff04880ee3d5d5db24527c41a230c67684f29367076f87542"
STAGE3_REFERENCE_PATH = "configs/references/stage3_teacher_quality_references_v1.json"
STAGE3_REFERENCE_SHA256 = "9de08276035d2a0e7403d84d4b8a64a079bec83c9c0a1354abf607c9b960d194"
COCO_TRAIN2014_IMAGE_COUNT = 82_783
STAGE3_ELIGIBLE_COUNT = 82_118
STAGE3_TRAIN_COUNT = 81_927
STAGE3_MONITOR_COUNT = 191
_IMAGE_ID = re.compile(r"^COCO_train2014_[0-9]{12}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Stage3DataError(ValueError):
    """Frozen Stage 3 split, input image or full-image label is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _id_order_sha256(ids: list[str] | tuple[str, ...]) -> str:
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CocoStage3Cohorts:
    manifest: dict[str, Any]
    manifest_sha256: str
    reference: dict[str, Any]
    reference_sha256: str
    training: tuple[dict[str, Any], ...]
    monitor: tuple[dict[str, Any], ...]
    all_rows: tuple[dict[str, Any], ...]

    @property
    def training_ids(self) -> tuple[str, ...]:
        return tuple(row["image_id"] for row in self.training)

    @property
    def monitor_ids(self) -> tuple[str, ...]:
        return tuple(row["image_id"] for row in self.monitor)

    def pilot_image_rows(self) -> dict[str, dict[str, Any]]:
        """Resolve the locked generation cohorts, including retain exclusions."""
        rows = {row["image_id"]: row for row in self.all_rows}
        for role, size in (("calibration", 128), ("comparison", 384)):
            ids = self.reference[f"{role}_ids"]
            retain_ids = self.reference[f"{role}_retain_view_ids"]
            excluded = [row for row in self.reference["retain_ineligible_generation_images"]
                        if row["role"] == role]
            missing = {row["image_id"] for row in excluded}
            if (len(ids) != size or len(set(ids)) != size or len(excluded) != 2
                    or [i for i in ids if i in rows] != retain_ids
                    or set(ids) - rows.keys() != missing):
                raise Stage3DataError(f"Stage 3 {role} generation/retain membership differs")
            for row in excluded:
                height, width = row["source_height"], row["source_width"]
                if (not _IMAGE_ID.fullmatch(row["image_id"]) or not _SHA256.fullmatch(row["image_sha256"])
                        or min(height, width) <= 0 or min(136, height // 3, width // 4) >= 80):
                    raise Stage3DataError(f"invalid Stage 3 retain exclusion: {row['image_id']}")
                rows[row["image_id"]] = row
        ordered = self.reference["calibration_ids"] + self.reference["comparison_ids"]
        if (len(set(ordered)) != 512 or len(set(self.reference["homography64_ids"])) != 64
                or not set(self.reference["homography64_ids"]) <= set(self.reference["comparison_ids"])):
            raise Stage3DataError("Stage 3 pilot cohorts overlap or H64 membership differs")
        return {image_id: rows[image_id] for image_id in ordered}


def load_coco_stage3_cohorts() -> CocoStage3Cohorts:
    """Load the public compact ID/hash table and check every locked digest."""
    assets = Path(__file__).resolve().parents[1] / "recipes"
    manifest_path = assets / "cohorts" / Path(STAGE3_COHORT_MANIFEST).name
    if _sha256(manifest_path) != STAGE3_COHORT_MANIFEST_SHA256:
        raise Stage3DataError("Stage 3 fixed cohort manifest SHA256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or
            manifest.get("cohort_id") != "coco_stage3_full_image_v1" or
            manifest.get("dataset") != "COCO train2014"):
        raise Stage3DataError("unsupported Stage 3 cohort manifest")
    rows_spec = manifest.get("metadata_file", {})
    relative = rows_spec.get("path")
    if relative != "configs/cohorts/coco_stage3_full_image_v1.csv.gz":
        raise Stage3DataError("Stage 3 cohort metadata path is not the fixed repository path")
    rows_path = assets / "cohorts" / Path(relative).name
    if _sha256(rows_path) != STAGE3_COHORT_ROWS_SHA256 or rows_spec.get("sha256") != STAGE3_COHORT_ROWS_SHA256:
        raise Stage3DataError("Stage 3 ordered cohort row SHA256 mismatch")
    with gzip.open(rows_path, "rt", newline="", encoding="utf-8") as stream:
        rows = tuple(dict(row) for row in csv.DictReader(stream))
    if len(rows) != STAGE3_ELIGIBLE_COUNT or len(rows) != rows_spec.get("rows"):
        raise Stage3DataError("Stage 3 eligible cohort row count mismatch")
    if list(rows[0]) != ["image_id", "relative_path", "image_sha256", "source_height",
                        "source_width", "role", "export_index"]:
        raise Stage3DataError("Stage 3 cohort metadata columns differ from the frozen schema")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)) or any(not _IMAGE_ID.fullmatch(value) for value in ids):
        raise Stage3DataError("Stage 3 cohort IDs are invalid or duplicated")
    training = tuple(row for row in rows if row["role"] == "train")
    monitor = tuple(row for row in rows if row["role"] == "monitor")
    train_ids, monitor_ids = [r["image_id"] for r in training], [r["image_id"] for r in monitor]
    if (len(training), len(monitor)) != (STAGE3_TRAIN_COUNT, STAGE3_MONITOR_COUNT):
        raise Stage3DataError("Stage 3 train/monitor split count mismatch")
    if (set(train_ids) & set(monitor_ids) or
            _id_order_sha256(ids) != manifest.get("ordered_ids_sha256") or
            _id_order_sha256(train_ids) != manifest.get("train_order_sha256") or
            _id_order_sha256(monitor_ids) != manifest.get("monitor_order_sha256")):
        raise Stage3DataError("Stage 3 split overlap, row order or ID-order digest mismatch")
    export_rows = [None] * len(rows)
    for row in rows:
        if (row["relative_path"] != f"train2014/{row['image_id']}.jpg" or
                not _SHA256.fullmatch(row["image_sha256"])):
            raise Stage3DataError(f"invalid Stage 3 image path/hash row: {row['image_id']}")
        try:
            height, width = int(row["source_height"]), int(row["source_width"])
            index = int(row["export_index"])
        except (KeyError, TypeError, ValueError) as error:
            raise Stage3DataError(f"invalid Stage 3 source dimensions: {row['image_id']}") from error
        if min(height, width) <= 0 or min(136, height // 3, width // 4) < 80:
            raise Stage3DataError(f"Stage 3 image does not meet adaptive crop eligibility: {row['image_id']}")
        if not 0 <= index < len(rows) or export_rows[index] is not None:
            raise Stage3DataError(f"invalid or duplicate teacher export index: {row['image_id']}")
        export_rows[index] = row
    if _id_order_sha256([row["image_id"] for row in export_rows]) != manifest.get("teacher_export_order_sha256"):
        raise Stage3DataError("Stage 3 historical teacher export order SHA256 mismatch")

    reference_path = assets / "references" / Path(STAGE3_REFERENCE_PATH).name
    if _sha256(reference_path) != STAGE3_REFERENCE_SHA256:
        raise Stage3DataError("Stage 3 teacher reference metadata SHA256 mismatch")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    ref = manifest.get("phase10b1_fixed_cohort_reference_path")
    if (ref != STAGE3_REFERENCE_PATH or
            manifest.get("phase10b1_fixed_cohort_reference_sha256") != STAGE3_REFERENCE_SHA256 or
            reference.get("source_protocol") != "phase10b1_pilot_completion_gate_v1"):
        raise Stage3DataError("Stage 3 frozen pilot reference identity mismatch")
    return CocoStage3Cohorts(manifest, STAGE3_COHORT_MANIFEST_SHA256,
                             reference, STAGE3_REFERENCE_SHA256, training, monitor, tuple(export_rows))



def verify_coco_stage3_dataset(image_root, cohorts=None, progress=None):
    cohorts = cohorts or load_coco_stage3_cohorts()
    root = Path(image_root)
    for row in progress_iter(cohorts.all_rows, progress, "Verifying Stage 3 COCO image hashes", len(cohorts.all_rows)):
        path = root / (row["image_id"] + ".jpg")
        if path.is_symlink() or not path.is_file() or _sha256(path) != row["image_sha256"]:
            raise Stage3DataError(f"COCO image identity differs: {row['image_id']}")
    return {"status": "VERIFIED", "eligible_images": len(cohorts.all_rows),
            "image_hashes_verified": len(cohorts.all_rows)}


def discover_images(image_root, progress=None):
    """Resolve a flat directory of user images into stable, safe source rows."""
    root = Path(image_root).expanduser().absolute()
    if not root.is_dir():
        raise ValueError(f"image directory not found: {root}")
    rows = []
    paths = [path for path in sorted(root.iterdir())
             if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
    for path in progress_iter(paths, progress, "Discovering Stage 3 source images", len(paths)):
        if path.is_symlink() or not path.is_file() or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", path.stem):
            raise ValueError(f"unsafe image path: {path}")
        image = read_coco_grayscale(path)
        height, width = image.shape[-2:]
        rows.append({"image_id": path.stem, "relative_path": path.name,
                     "image_sha256": _sha256(path), "source_height": int(height),
                     "source_width": int(width)})
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("image directory must contain images with unique safe stems")
    return rows


class Stage3PairDataset(Dataset):
    """Read full-image labels and render each logical draw on demand."""
    def __init__(self, image_root, teacher_root, *, seed, retain_threshold, photo_config,
                 formal=False, fixed_coco_cohort=False, split="train", progress=None):
        self.image_root = Path(image_root).expanduser().absolute()
        self.teacher_root = Path(teacher_root).expanduser().absolute()
        self.seed, self.retain_threshold, self.photo_config = seed, retain_threshold, photo_config
        if not 0 < float(retain_threshold) < 1:
            raise ValueError("retain threshold must lie in (0,1)")
        manifest_path = self.teacher_root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("complete teacher manifest required")
        self.manifest = json.loads(manifest_path.read_text())
        m = self.manifest
        verify_teacher_manifest(self.teacher_root, m, expected_ids=m["images"],
            expected_parent_sha256=m["parent_checkpoint_sha256"],
            expected_generation_receipt_sha256=m["generation_calibration_receipt_sha256"],
            expected_retain_receipt_sha256=m["retain_calibration_receipt_sha256"],
            expected_pilot_gate_receipt_sha256=m["pilot_gate_receipt_sha256"], progress=progress)
        if formal or fixed_coco_cohort:
            if formal and (m.get("fixture_only") is not False or m.get("profile") == "custom"):
                raise ValueError("formal training requires formal teachers")
            cohorts = load_coco_stage3_cohorts()
            verify_coco_stage3_dataset(self.image_root, cohorts, progress=progress)
            expected_ids = [r["image_id"] for r in cohorts.all_rows]
            if formal and m["images"] != expected_ids:
                raise ValueError("formal teacher order differs from the fixed cohort")
            if fixed_coco_cohort and m["images"] != expected_ids:
                raise ValueError("teacher image order differs from the fixed Stage 3 cohort")
            rows = cohorts.training if split == "train" else cohorts.monitor
        else:
            rows = discover_images(self.image_root, progress=progress)
        self.records = {r["image_id"]: r for r in m["image_records"]}
        self.rows = [dict(r, source_height=int(r["source_height"]),
                          source_width=int(r["source_width"])) for r in rows]
        source_rows = (cohorts.all_rows if formal or fixed_coco_cohort else self.rows)
        for row in progress_iter(source_rows, progress, "Validating Stage 3 teacher lineage", len(source_rows)):
            row = dict(row)
            row["source_height"], row["source_width"] = int(row["source_height"]), int(row["source_width"])
            record = self.records.get(row["image_id"])
            if (not record or record["image_sha256"] != row["image_sha256"] or
                    (record["source_height"], record["source_width"]) !=
                    (row["source_height"], row["source_width"])):
                raise ValueError(f"teacher/source mismatch: {row['image_id']}")
            if min(136, row["source_height"] // 3, row["source_width"] // 4) < 80:
                raise ValueError(f"image too small for Adaptive Crop: {row['image_id']}")
        from ..storage import sha256_file, sha256_value
        self.identity = {"manifest_sha256": sha256_file(manifest_path),
                         "rows_sha256": sha256_value(self.rows), "split": split,
                         "sample_count": len(self.rows), "formal": formal, "retain_threshold": float(retain_threshold)}

    @property
    def identities(self):
        return [r["image_id"] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, request):
        index, draw = request if isinstance(request, tuple) else (request, request)
        row = self.rows[int(index)]
        image_id = row["image_id"]
        image = read_coco_grayscale(self.image_root / Path(row["relative_path"]).name)
        if tuple(image.shape[-2:]) != (row["source_height"], row["source_width"]):
            raise ValueError(f"image dimensions changed: {image_id}")
        label_path = self.teacher_root / f"{image_id}.npz"
        if label_path.is_symlink() or _sha256(label_path) != self.records[image_id]["label_sha256"]:
            raise ValueError(f"teacher label changed: {image_id}")
        with np.load(label_path, allow_pickle=False) as archive:
            points = torch.from_numpy(archive["points"].copy())
            scores = torch.from_numpy(archive["scores"].copy())
            coverage = torch.from_numpy(archive["coverage"].copy())
        sample = render_stage3_pair(image, points, scores, seed=self.seed, draw=int(draw),
            retain_threshold=self.retain_threshold, photo_config=self.photo_config, coverage=coverage)
        sample.update(sample_id=image_id, draw=torch.tensor(int(draw), dtype=torch.int64))
        return sample
