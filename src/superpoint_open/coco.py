"""Frozen COCO Stage 2 cohort and image identity checks.

Only IDs, image hashes, homography seeds, and their provenance are bundled.
The dataset images remain external under ``data/coco``.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from .geometry import tf1_bilinear_center_crop
from .cli_progress import progress_iter


COHORT_MANIFEST_RELATIVE = "configs/cohorts/coco_stage2_fixed_cohorts_v1.json"
COHORT_MANIFEST_SHA256 = "f1796f7a0b6044a43f178e01b62525f8d2784d82a295bc1d7f288c0a3035b254"
COCO_IMAGE_COUNT = 82_783
STAGE2_TRAIN_COUNT = 75_824
KNOWN_EVAL_EXCLUDED_COUNT = 4_959
CALIBRATION_COUNT = 256
TRAJECTORY_COUNT = 256
MAIN_COUNT = 2_000
INPUT_HW = (240, 320)
_IMAGE_ID = re.compile(r"^COCO_train2014_([0-9]{12})$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

HA_HOMOGRAPHY = {
    "translation": True,
    "rotation": True,
    "scaling": True,
    "perspective": True,
    "scaling_amplitude": 0.2,
    "perspective_amplitude_x": 0.2,
    "perspective_amplitude_y": 0.2,
    "patch_ratio": 0.85,
    "max_angle": 3.141592653589793,
    "allow_artifacts": True,
}


class CocoDataError(ValueError):
    """COCO data or fixed cohort metadata does not match the frozen contract."""


@dataclass(frozen=True)
class CocoStage2Cohorts:
    manifest: dict[str, Any]
    manifest_sha256: str
    training: tuple[dict[str, str], ...]
    known_eval_excluded: tuple[dict[str, str], ...]
    calibration: tuple[dict[str, str], ...]
    trajectory: tuple[dict[str, str], ...]
    main: tuple[dict[str, str], ...]
    validation: tuple[dict[str, str], ...]

    @property
    def training_ids(self) -> tuple[str, ...]:
        return tuple(row["image_id"] for row in self.training)

    @property
    def train_id_set(self) -> frozenset[str]:
        return frozenset(self.training_ids)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _id_order_sha256(rows: Iterable[dict[str, Any]]) -> str:
    value = "\n".join(row["image_id"] for row in rows) + "\n"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_csv(path: Path, *, compressed: bool = False) -> tuple[dict[str, str], ...]:
    opener = gzip.open if compressed else Path.open
    if compressed:
        stream = opener(path, "rt", newline="", encoding="utf-8")
    else:
        stream = opener(path, "r", newline="", encoding="utf-8")
    with stream:
        return tuple(dict(row) for row in csv.DictReader(stream))


def _check_rows(rows: tuple[dict[str, str], ...], *, expected_count: int,
                has_homography: bool, label: str, has_eval_homography: bool = False) -> None:
    if len(rows) != expected_count:
        raise CocoDataError(f"{label} has {len(rows)} rows; expected {expected_count}")
    ids = [row.get("image_id") for row in rows]
    if any(not isinstance(value, str) or not _IMAGE_ID.fullmatch(value) for value in ids):
        raise CocoDataError(f"{label} contains an invalid COCO train2014 image ID")
    if len(set(ids)) != len(ids):
        raise CocoDataError(f"{label} contains duplicate image IDs")
    for row in rows:
        if row.get("relative_path") != f"{row['image_id']}.jpg":
            raise CocoDataError(f"{label} image path does not match its image ID")
        if not _SHA256.fullmatch(row.get("image_sha256", "")):
            raise CocoDataError(f"{label} has an invalid source image SHA256")
        if has_homography:
            if not row.get("ha_seed", "").isdigit() or not _SHA256.fullmatch(
                    row.get("homography_sequence_sha256", "")):
                raise CocoDataError(f"{label} has invalid frozen HA identity")
        if has_eval_homography:
            if (not row.get("eval_seed", "").isdigit()
                    or not _SHA256.fullmatch(row.get("eval_homography_f32le_sha256", ""))):
                raise CocoDataError(f"{label} has invalid frozen evaluation homography identity")
            try:
                matrix = np.asarray(json.loads(row["eval_homography_json"]), dtype="<f4")
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as error:
                raise CocoDataError(f"{label} has an unreadable evaluation homography") from error
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or hashlib.sha256(matrix.tobytes(order="C")).hexdigest()
                    != row["eval_homography_f32le_sha256"]):
                raise CocoDataError(f"{label} evaluation homography matrix/hash mismatch")


def _cohort_file(base: Path, relative: str) -> Path:
    path = Path(relative)
    if path.parent.as_posix() != "configs/cohorts" or path.name in ("", ".", ".."):
        raise CocoDataError("invalid cohort reference")
    return base / path.name


def load_coco_stage2_cohorts(cohort_dir: str | Path | None = None) -> CocoStage2Cohorts:
    """Load and integrity-check the bundled, historical COCO ID manifests."""
    base = Path(cohort_dir) if cohort_dir is not None else Path(__file__).parent / "recipes" / "cohorts"
    manifest_path = base / Path(COHORT_MANIFEST_RELATIVE).name
    digest = _sha256(manifest_path)
    if digest != COHORT_MANIFEST_SHA256:
        raise CocoDataError("frozen COCO Stage 2 cohort manifest SHA256 mismatch")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CocoDataError(f"cannot read frozen COCO cohort manifest: {error}") from error
    if (manifest.get("schema_version") != 1
            or manifest.get("cohort_id") != "coco_stage2_fixed_cohorts_v1"
            or manifest.get("dataset") != "COCO train2014"):
        raise CocoDataError("unsupported COCO Stage 2 cohort manifest")

    def referenced_rows(section: str, *, compressed: bool = False,
                        has_homography: bool = False) -> tuple[dict[str, str], ...]:
        spec = manifest[section]
        relative = spec["file"]
        target = _cohort_file(base, relative)
        if _sha256(target) != spec["sha256"]:
            raise CocoDataError(f"frozen COCO cohort file SHA256 mismatch: {relative}")
        rows = _read_csv(target, compressed=compressed)
        _check_rows(rows, expected_count=spec["count"], has_homography=has_homography,
                    label=section)
        if _id_order_sha256(rows) != spec["id_order_sha256"]:
            raise CocoDataError(f"frozen COCO {section} ID order hash mismatch")
        return rows

    train = referenced_rows("training", compressed=True, has_homography=True)
    excluded_spec = manifest["known_eval_excluded"]
    excluded_path = _cohort_file(base, excluded_spec["file"])
    if _sha256(excluded_path) != excluded_spec["sha256"]:
        raise CocoDataError("frozen COCO known-evaluation exclusion file hash mismatch")
    excluded = _read_csv(excluded_path)
    if (len(excluded) != KNOWN_EVAL_EXCLUDED_COUNT
            or len({row.get("image_id") for row in excluded}) != len(excluded)
            or _id_order_sha256(excluded) != excluded_spec["id_order_sha256"]):
        raise CocoDataError("frozen COCO known-evaluation exclusion list is invalid")
    for row in excluded:
        if not _IMAGE_ID.fullmatch(row.get("image_id", "")):
            raise CocoDataError("known-evaluation exclusion list contains an invalid image ID")

    fixed = manifest["fixed_cohorts"]
    result: dict[str, tuple[dict[str, str], ...]] = {}
    for split, count in (("calibration", CALIBRATION_COUNT), ("validation", CALIBRATION_COUNT),
                         ("trajectory", TRAJECTORY_COUNT), ("main", MAIN_COUNT)):
        spec = fixed[split]
        target = _cohort_file(base, spec["file"])
        if _sha256(target) != spec["sha256"]:
            raise CocoDataError(f"frozen COCO {split} cohort file SHA256 mismatch")
        rows = _read_csv(target)
        _check_rows(rows, expected_count=count, has_homography=split != "main",
                    label=split, has_eval_homography=True)
        if _id_order_sha256(rows) != spec["id_order_sha256"]:
            raise CocoDataError(f"frozen COCO {split} image order hash mismatch")
        result[split] = rows

    train_ids = {row["image_id"] for row in train}
    excluded_ids = {row["image_id"] for row in excluded}
    calibration_ids = {row["image_id"] for row in result["calibration"]}
    validation_ids = {row["image_id"] for row in result["validation"]}
    trajectory_ids = {row["image_id"] for row in result["trajectory"]}
    main_ids = {row["image_id"] for row in result["main"]}
    if train_ids & (excluded_ids | calibration_ids | trajectory_ids | main_ids):
        raise CocoDataError("a COCO Stage 2 training image overlaps a fixed evaluation cohort")
    eval_sets = (calibration_ids, validation_ids, trajectory_ids, main_ids)
    if len(set.union(*eval_sets)) != sum(map(len, eval_sets)):
        raise CocoDataError("fixed COCO calibration, trajectory and main cohorts overlap")
    if not (calibration_ids | validation_ids | trajectory_ids) <= excluded_ids:
        raise CocoDataError("calibration/trajectory IDs are absent from the frozen known-evaluation union")
    if main_ids & excluded_ids:
        raise CocoDataError("new fixed main IDs unexpectedly overlap the historical exclusion union")
    if len(train_ids | excluded_ids | main_ids) != COCO_IMAGE_COUNT:
        raise CocoDataError("frozen COCO split does not reconstruct 82,783 unique images")
    if len(train_ids | excluded_ids | main_ids) != len(train_ids) + len(excluded_ids) + len(main_ids):
        raise CocoDataError("COCO training, exclusion and main partitions are not disjoint")
    if (len(train) != STAGE2_TRAIN_COUNT
            or len(excluded) != KNOWN_EVAL_EXCLUDED_COUNT
            or len(train) + len(result["main"]) != 77_824
            or len(train) + len(excluded) + len(result["main"]) != COCO_IMAGE_COUNT):
        raise CocoDataError("frozen COCO Stage 2 partition counts do not match Phase 8B.6")
    return CocoStage2Cohorts(manifest, digest, train, excluded, result["calibration"],
                             result["trajectory"], result["main"], result["validation"])


def teacher_ha_seed(image_id: str, *, require_coco: bool = True) -> int:
    """Phase 8B.1 ID-keyed seed for the 99 sampled Stage 2 HA transforms."""
    if require_coco and not _IMAGE_ID.fullmatch(image_id):
        raise CocoDataError(f"invalid COCO image ID for HA seed: {image_id!r}")
    raw = hashlib.sha256(f"0:{image_id}:0:0".encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "little") % (2**63 - 1)


def read_coco_grayscale(path: str | Path) -> torch.Tensor:
    """Decode BGR with the frozen TF1 RGB-to-gray coefficients."""
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None:
        raise CocoDataError(f"cannot decode COCO image: {path}")
    bgr = value.astype(np.float32, copy=False)
    gray = bgr[..., 2] * 0.2989 + bgr[..., 1] * 0.5870 + bgr[..., 0] * 0.1140
    return torch.from_numpy((gray / 255.0)[None].copy())


def read_coco_stage2_image(path: str | Path) -> torch.Tensor:
    """Decode and TF1 bilinear center-crop one COCO image to 240x320."""
    image = read_coco_grayscale(path)
    resized, _ = tf1_bilinear_center_crop(image[None], INPUT_HW)
    result = resized[0].contiguous()
    if tuple(result.shape) != (1, *INPUT_HW) or not bool(torch.isfinite(result).all()):
        raise CocoDataError(f"COCO Stage 2 preprocessing returned an invalid image: {path}")
    if bool((result < 0).any()) or bool((result > 1).any()):
        raise CocoDataError(f"COCO Stage 2 image is outside [0,1]: {path}")
    return result



def verify_coco_stage2_dataset(image_root, *, verify_hashes=True, decode="sample", progress=None):
    """Verify the external train2014 directory against the bundled fixed split."""
    if decode not in {"none", "sample", "all"}:
        raise ValueError("decode must be none, sample or all")
    root = Path(image_root)
    cohorts = load_coco_stage2_cohorts()
    files = sorted(root.glob("*.jpg"))
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise CocoDataError("COCO contains a symlink or non-regular file")
    expected = cohorts.train_id_set | {r["image_id"] for r in cohorts.known_eval_excluded} | {r["image_id"] for r in cohorts.main}
    actual = {p.stem for p in files}
    if len(files) != COCO_IMAGE_COUNT or actual != expected:
        raise CocoDataError(f"COCO split mismatch: {len(files)} files, expected {COCO_IMAGE_COUNT}")
    rows = [*cohorts.training, *cohorts.calibration, *cohorts.validation, *cohorts.trajectory, *cohorts.main]
    hashed = decoded = 0
    for i, row in enumerate(progress_iter(rows, progress, "Verifying COCO hashes and decoding", len(rows))):
        path = root / row["relative_path"]
        if verify_hashes:
            if _sha256(path) != row["image_sha256"]:
                raise CocoDataError(f"COCO image content SHA256 mismatch: {row['image_id']}")
            hashed += 1
        if decode == "all" or (decode == "sample" and i == 0):
            read_coco_stage2_image(path)
            decoded += 1
    return {"status": "READY_FIXED_COHORTS", "image_count": len(files),
            "training_images": len(cohorts.training), "image_hashes_verified": hashed,
            "decoded_images": decoded, "cohort_manifest_sha256": cohorts.manifest_sha256}
