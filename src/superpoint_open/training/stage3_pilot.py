"""Stage 3 fixed-cohort pilot evidence and independent gate recomputation."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping
import cv2
import numpy as np
import torch
from ..evaluation import bidirectional_homography_metrics, equal_weight_image_rmse_mean
from ..storage import sha256_file, sha256_value
from ..cli_progress import progress_iter
from .stage3_teacher import (Stage3TeacherError, TILE_HW, TILE_STRIDE_HW, TEACHER_PROTOCOL_ID,
    GENERATION_CANDIDATE_FLOOR, canonical_sha256, merge_tile_keypoints, tile_origins,
    calibrate_generation_threshold, calibrate_retain_threshold, evaluate_stage3_quality_gates)

class Stage3PilotEvidenceError(Stage3TeacherError):
    pass

FORMAL_PILOT_PROFILE_ID = "phase10b1_formal_pilot_v1"
PILOT_PARITY_IDS = (
    ("calibration", "COCO_train2014_000000088914"),
    ("calibration", "COCO_train2014_000000415909"),
    ("calibration", "COCO_train2014_000000021276"),
    ("comparison", "COCO_train2014_000000376838"),
    ("comparison", "COCO_train2014_000000166126"),
    ("comparison", "COCO_train2014_000000039913"),
)

def _pilot_quality_metrics_payload(*, profile_id: str, fixture_only: bool,
                                   identity: dict[str, Any], parity: dict[str, Any],
                                   generation: dict[str, Any], retain: dict[str, Any],
                                   homography: dict[str, Any], seam: dict[str, Any],
                                   black_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the shared gate payload from measured profile-specific rows."""
    expected_black_ids = ["black_frame_8", "black_frame_17"]
    all_reference_conditions_present = (
        [row.get("fixture_id") for row in black_rows] == expected_black_ids
        and all(row.get("reference_artifact_detections") == 0
                and row.get("control_artifact_detections") == 0 for row in black_rows))
    if fixture_only:
        if not profile_id.startswith("phase19c6r_h2_reduced_cpu_"):
            raise Stage3PilotEvidenceError("fixture metrics require an explicit reduced profile")
    elif profile_id != FORMAL_PILOT_PROFILE_ID:
        raise Stage3PilotEvidenceError("formal metrics require the formal pilot profile")
    return {"profile_id": profile_id, "fixture_only": fixture_only,
        "identity": identity, "parity": parity, "generation": generation,
        "retain": retain, "homography": homography, "seam": seam,
        "black_frame_artifacts": {
            "fixture_ids": [row.get("fixture_id") for row in black_rows],
            "all_reference_conditions_present": all_reference_conditions_present,
            "new_isolated_responses": sum(bool(row.get("new_isolated_response"))
                                           for row in black_rows),
            "per_fixture": black_rows}}

def _candidate_arrays(exported: dict[str, Any]) -> dict[str, np.ndarray]:
    points, scores, offsets = [], [], [0]
    for xy, value in exported["candidates"]:
        p = np.ascontiguousarray(xy, dtype="<f4").reshape(-1, 2)
        s = np.ascontiguousarray(value, dtype="<f4").reshape(-1)
        if len(p) != len(s):
            raise Stage3PilotEvidenceError("full-image tile candidate point/score lengths differ")
        points.append(p)
        scores.append(s)
        offsets.append(offsets[-1] + len(p))
    return {"candidate_points": np.concatenate(points) if points else np.empty((0, 2), "<f4"),
            "candidate_scores": np.concatenate(scores) if scores else np.empty(0, "<f4"),
            "candidate_offsets": np.asarray(offsets, dtype="<i8"),
            "tile_origins_yx": np.asarray(exported["tile_origins_yx"], dtype="<i4").reshape(-1, 2),
            "source_hw": np.asarray(exported["source_hw"], dtype="<i4"),
            "coverage": np.asarray(exported["coverage"], dtype=np.uint8),
            "tile_records_json": np.asarray(json.dumps(exported["tile_records"], sort_keys=True,
                                                        separators=(",", ":"))),
            "merge_json": np.asarray(json.dumps(exported["merge"], sort_keys=True,
                                                  separators=(",", ":"))),
        "tile_hw": np.asarray(exported.get("tile_hw", TILE_HW), dtype="<i4"),
        "stride_hw": np.asarray(exported.get("stride_hw", TILE_STRIDE_HW), dtype="<i4"),
            "profile_id": np.asarray(exported.get("profile_id", FORMAL_PILOT_PROFILE_ID)),
            "candidate_cache_sha256": np.asarray(exported["candidate_cache_sha256"]),
            "cache_floor": np.asarray(float(exported["cache_floor"]), dtype=np.float64)}

def _candidate_cache_digest(image_id: str, source_hw: tuple[int, int], origins: list[tuple[int, int]],
                            candidates: list[tuple[np.ndarray, np.ndarray]], floor: float) -> str:
    digest = hashlib.sha256()
    digest.update(canonical_sha256({"image_id": image_id, "source_hw": list(source_hw),
                                    "origins_yx": [list(row) for row in origins],
                                    "candidate_floor": float(floor)}).encode())
    for points, scores in candidates:
        p = np.ascontiguousarray(points, dtype="<f4")
        s = np.ascontiguousarray(scores, dtype="<f4")
        digest.update(str(p.shape).encode())
        digest.update(p.tobytes())
        digest.update(str(s.shape).encode())
        digest.update(s.tobytes())
    return digest.hexdigest()

def _load_export(path: Path, *, expected_image_id: str | None = None,
                 expected_image_sha256: str | None = None,
                 expected_parent_checkpoint_sha256: str | None = None,
                 expected_generation_threshold: float | None = None,
                 expected_profile_id: str = FORMAL_PILOT_PROFILE_ID,
                 expected_tile_hw: tuple[int, int] | None = None,
                 expected_stride_hw: tuple[int, int] | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise Stage3PilotEvidenceError(f"pilot full-image export is missing or unsafe: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key].copy() for key in data.files}
    identity = (
        (expected_image_id is None or str(values.get("image_id", np.asarray("")).item()) == expected_image_id)
        and (expected_image_sha256 is None or str(values.get("image_sha256", np.asarray("")).item())
             == expected_image_sha256)
        and (expected_parent_checkpoint_sha256 is None
             or str(values.get("parent_checkpoint_sha256", np.asarray("")).item())
             == expected_parent_checkpoint_sha256)
        and (expected_generation_threshold is None
             or float(values.get("export_threshold", np.asarray(np.nan)).item())
             == float(expected_generation_threshold))
        and str(values.get("profile_id", np.asarray("")).item()) == expected_profile_id
    )
    if not identity:
        raise Stage3PilotEvidenceError(f"pilot export identity differs from its expected source: {path.name}")
    offsets = values["candidate_offsets"].astype(np.int64)
    points, scores = values["candidate_points"], values["candidate_scores"]
    if (len(offsets) != len(values["tile_origins_yx"]) + 1 or offsets[0] != 0
            or offsets[-1] != len(points) or len(points) != len(scores)
            or np.any(np.diff(offsets) < 0) or points.ndim != 2 or points.shape[1:] != (2,)
            or scores.ndim != 1):
        raise Stage3PilotEvidenceError(f"pilot export tile offsets are invalid: {path.name}")
    candidates = [(points[offsets[i]:offsets[i + 1]], scores[offsets[i]:offsets[i + 1]])
                  for i in range(len(offsets) - 1)]
    source_hw = tuple(map(int, values["source_hw"].tolist()))
    tile_hw = tuple(map(int, values["tile_hw"].tolist()))
    stride_hw = tuple(map(int, values["stride_hw"].tolist()))
    origins = [tuple(map(int, row)) for row in values["tile_origins_yx"].tolist()]
    floor = float(values["cache_floor"])
    threshold = float(values["export_threshold"])
    profile_id = str(values["profile_id"].item())
    image_id = str(values["image_id"].item())
    image_sha256 = str(values["image_sha256"].item())
    parent_sha256 = str(values["parent_checkpoint_sha256"].item())
    seed = int(values["seed"].item())
    teacher_protocol_id = str(values["teacher_protocol_id"].item())
    exported_points = np.asarray(values["exported_points"])
    exported_scores = np.asarray(values["exported_scores"])
    coverage = np.asarray(values["coverage"])
    tile_records = json.loads(str(values["tile_records_json"].item()))
    saved_merge = json.loads(str(values["merge_json"].item()))
    if (min(source_hw) <= 0 or min(tile_hw) <= 0 or min(stride_hw) <= 0
            or profile_id != expected_profile_id
            or not re.fullmatch(r"[0-9a-f]{64}", image_sha256)
            or not re.fullmatch(r"[0-9a-f]{64}", parent_sha256)
            or seed < 0 or teacher_protocol_id != TEACHER_PROTOCOL_ID
            or not (0.0 < threshold < 1.0)
            or floor != GENERATION_CANDIDATE_FLOOR
            or (expected_tile_hw is not None and tile_hw != tuple(expected_tile_hw))
            or (expected_stride_hw is not None and stride_hw != tuple(expected_stride_hw))
            or origins != tile_origins(*source_hw, tile_hw, stride_hw)
            or not np.isfinite(points).all() or not np.isfinite(scores).all()
            or np.any(scores < floor) or np.any(scores > 1.0)
            or np.any(points < 0)
            or np.any(points[:, 0] >= tile_hw[1])
            or np.any(points[:, 1] >= tile_hw[0])
            or exported_points.ndim != 2 or exported_points.shape[1:] != (2,)
            or exported_scores.shape != (len(exported_points),)
            or not np.isfinite(exported_points).all() or not np.isfinite(exported_scores).all()
            or coverage.shape != source_hw or coverage.dtype != np.uint8
            or not isinstance(tile_records, list) or len(tile_records) != len(origins)
            or [tuple(row.get("origin_yx", ())) for row in tile_records] != origins):
        raise Stage3PilotEvidenceError(f"pilot candidate values or tile geometry are invalid: {path.name}")
    merged_points, merged_scores, merge = merge_tile_keypoints(
        candidates, origins, source_hw, nms=4, threshold=threshold, top_k=0, tile_hw=tile_hw)
    if (not np.array_equal(exported_points, merged_points.astype(np.float32))
            or not np.array_equal(exported_scores, merged_scores.astype(np.float32))
            or merge != saved_merge):
        raise Stage3PilotEvidenceError(f"pilot saved merged points/scores differ from raw candidates: {path.name}")
    cache_sha = _candidate_cache_digest(image_id, source_hw,
                                        origins, candidates, floor)
    if cache_sha != str(values["candidate_cache_sha256"].item()):
        raise Stage3PilotEvidenceError(f"pilot candidate cache digest mismatch: {path.name}")
    values["candidates"] = candidates
    values["origins"] = origins
    values["source_hw_tuple"] = source_hw
    values["tile_hw_tuple"] = tile_hw
    values["stride_hw_tuple"] = stride_hw
    values["tile_records"] = tile_records
    values["merge"] = saved_merge
    values["points"] = values["exported_points"]
    values["scores"] = values["exported_scores"]
    if not np.isfinite(values["exported_points"]).all() or not np.isfinite(values["exported_scores"]).all():
        raise Stage3PilotEvidenceError(f"pilot merged export contains nonfinite points or scores: {path.name}")
    if "input_image" in values:
        image = np.asarray(values["input_image"], dtype="<f4")
        image_sha = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
        if (image.ndim != 2 or tuple(image.shape) != source_hw
                or image_sha != str(values["input_image_sha256"].item())):
            raise Stage3PilotEvidenceError(f"pilot embedded source image is invalid: {path.name}")
    values["canonical_source"] = str(path)
    return values

def _merge_export(export: dict[str, Any], threshold: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return merge_tile_keypoints(export["candidates"], export["origins"], export["source_hw_tuple"],
                                nms=4, threshold=float(threshold), top_k=0,
                                tile_hw=export.get("tile_hw_tuple", TILE_HW))

def _h64_pair_measure(clean_xy: np.ndarray, warp_xy: np.ndarray, homography: np.ndarray,
                      clean_valid: np.ndarray, warped_valid: np.ndarray) -> dict[str, Any]:
    """Use the same bidirectional mutual-NN/1px/3px/RMSE metric for all profiles."""
    return bidirectional_homography_metrics(clean_xy, warp_xy, homography,
                                            clean_valid, warped_valid)

def _seam_row(export: Mapping[str, Any], threshold: float) -> dict[str, Any]:
    points, _, merge = _merge_export(dict(export), threshold)
    height, width = tuple(export["source_hw_tuple"])
    origins = list(export["origins"])
    tile_hw = tuple(export.get("tile_hw_tuple", TILE_HW))
    distance = _internal_seam_geometry(height, width, origins, tile_hw=tile_hw)
    rounded = np.rint(points).astype(np.int64, copy=False)
    inside = ((rounded[:, 0] >= 0) & (rounded[:, 0] < width)
              & (rounded[:, 1] >= 0) & (rounded[:, 1] < height))
    selected = rounded[inside]
    counts, areas = {}, {}
    for key, low, high in (("0_4", 0, 4), ("4_8", 4, 8)):
        region = (distance >= low) & (distance < high)
        counts[key] = int(np.count_nonzero(region[selected[:, 1], selected[:, 0]])) if len(selected) else 0
        areas[key] = int(region.sum())
    point_total, area_total = sum(counts.values()), sum(areas.values())
    return {"points_0_4": counts["0_4"], "area_0_4": areas["0_4"],
        "points_4_8": counts["4_8"], "area_4_8": areas["4_8"],
        "points_0_8": point_total, "area_0_8": area_total,
        "density_per_megapixel": point_total / area_total * 1e6 if area_total else 0.0,
        "tile_origins_yx": [list(row) for row in origins], "merge": merge}

def _black_frame_measure(points: np.ndarray, mask: np.ndarray,
                         baseline: Mapping[str, Any]) -> dict[str, Any]:
    rounded = np.rint(points).astype(np.int64, copy=False)
    inside = ((rounded[:, 0] >= 0) & (rounded[:, 0] < mask.shape[1])
              & (rounded[:, 1] >= 0) & (rounded[:, 1] < mask.shape[0]))
    artifact_count = int(mask[rounded[inside, 1], rounded[inside, 0]].sum()) if inside.any() else 0
    reference_count = int(baseline["formal_artifact_detections"])
    control_count = int(baseline["control_artifact_detections"])
    return {"candidate_artifact_detections": artifact_count,
        "reference_artifact_detections": reference_count,
        "control_artifact_detections": control_count,
        "candidate_detection_count": int(len(points)),
        "new_isolated_response": bool(artifact_count > 0 and reference_count == 0
                                       and control_count == 0)}

def _cache_direct_measure(cached: dict[str, Any], direct: dict[str, Any], *,
                          threshold: float) -> dict[str, Any]:
    """Compare floor cache re-merged at the selected threshold with a separate inference export."""
    fields_equal = (
        str(cached["image_id"].item()) == str(direct["image_id"].item())
        and str(cached["image_sha256"].item()) == str(direct["image_sha256"].item())
        and str(cached["parent_checkpoint_sha256"].item()) == str(direct["parent_checkpoint_sha256"].item())
        and int(cached["seed"].item()) == int(direct["seed"].item())
        and str(cached["teacher_protocol_id"].item()) == str(direct["teacher_protocol_id"].item())
        and tuple(cached["source_hw_tuple"]) == tuple(direct["source_hw_tuple"])
        and tuple(cached["tile_hw_tuple"]) == tuple(direct["tile_hw_tuple"])
        and tuple(cached["stride_hw_tuple"]) == tuple(direct["stride_hw_tuple"])
        and np.array_equal(cached["tile_origins_yx"], direct["tile_origins_yx"])
        and np.array_equal(cached["candidate_offsets"], direct["candidate_offsets"])
        and np.array_equal(cached["candidate_points"], direct["candidate_points"])
        and np.array_equal(cached["candidate_scores"], direct["candidate_scores"])
        and np.array_equal(cached["coverage"], direct["coverage"])
        and np.array_equal(cached["tile_records_json"], direct["tile_records_json"])
        and float(cached["cache_floor"].item()) == float(direct["cache_floor"].item())
        and str(cached["candidate_cache_sha256"].item()) ==
            str(direct["candidate_cache_sha256"].item()))
    if not fields_equal:
        raise Stage3PilotEvidenceError("cache/direct export raw candidate fields or identity differ")
    if float(direct["export_threshold"].item()) != float(threshold):
        raise Stage3PilotEvidenceError("direct export was not run at the selected generation threshold")
    cached_points, cached_scores, _ = _merge_export(cached, threshold)
    floor_points, _, _ = _merge_export(cached, float(cached["cache_floor"].item()))
    direct_points = np.asarray(direct["exported_points"], dtype=np.float32)
    direct_scores = np.asarray(direct["exported_scores"], dtype=np.float32)
    exact = (np.array_equal(direct_points, cached_points.astype(np.float32))
             and np.array_equal(direct_scores, cached_scores.astype(np.float32)))
    return {"points_exact": bool(exact), "scores_exact": bool(exact),
        "candidate_cache_exact": True,
        "candidate_cache_sha256": str(cached["candidate_cache_sha256"].item()),
        "floor_threshold": float(cached["cache_floor"].item()),
        "selected_threshold": float(threshold),
        "floor_merged_point_count": int(len(floor_points)),
        "selected_merged_point_count": int(len(cached_points)),
        "threshold_changed_candidate_set": bool(
            float(cached["cache_floor"].item()) != float(threshold)
            and not np.array_equal(floor_points, cached_points)),
        "cache_point_count": int(len(cached_points)),
        "direct_point_count": int(len(direct_points))}

def _internal_seam_geometry(height: int, width: int, origins: list[tuple[int, int]],
                            *, tile_hw: tuple[int, int] = TILE_HW) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    x_edges, y_edges = set(), set()
    for y0, x0 in origins:
        x1, y1 = min(x0 + tile_hw[1], width), min(y0 + tile_hw[0], height)
        if 0 < x0 < width: x_edges.add(x0)
        if 0 < x1 < width: x_edges.add(x1)
        if 0 < y0 < height: y_edges.add(y0)
        if 0 < y1 < height: y_edges.add(y1)
    distance = np.full((height, width), np.inf, np.float32)
    for x in x_edges: distance = np.minimum(distance, np.abs(xx - x).astype(np.float32))
    for y in y_edges: distance = np.minimum(distance, np.abs(yy - y).astype(np.float32))
    return distance

def _hash_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

def _warp_h64_source(paths: Path, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str, str]:
    root = Path(paths)
    path = root / f"{row['image_id']}.jpg"
    if path.is_symlink() or sha256_file(path) != row["source_image_sha256"]:
        raise Stage3PilotEvidenceError(f"H64 source image SHA mismatch: {row['image_id']}")
    source = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if source is None or list(source.shape[:2]) != row["clean_hw"]:
        raise Stage3PilotEvidenceError(f"H64 source dimensions changed: {row['image_id']}")
    height, width = source.shape[:2]
    matrix = np.asarray(row["matrix_forward_xy"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise Stage3PilotEvidenceError(f"H64 homography matrix is invalid: {row['image_id']}")
    warped = cv2.warpPerspective(source, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((height, width), np.uint8), matrix, (width, height),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    ok_warp, warp_png = cv2.imencode(".png", warped, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    ok_mask, mask_png = cv2.imencode(".png", mask)
    warp_sha = _hash_array(warp_png)
    mask_sha = _hash_array(mask_png)
    if (not ok_warp or not ok_mask or warp_sha != row["warped_image_sha256"]
            or mask_sha != row["valid_mask_sha256"] or list(warped.shape[:2]) != row["warp_hw"]):
        raise Stage3PilotEvidenceError(f"H64 fixed PNG warp or mask identity changed: {row['image_id']}")
    bgr = warped.astype(np.float32)
    gray = (bgr[..., 2] * 0.2989 + bgr[..., 1] * 0.5870 + bgr[..., 0] * 0.1140) / 255.0
    return gray, mask > 0, warp_sha, mask_sha

def _reference_seam_totals(reference: dict[str, Any]) -> dict[str, float]:
    rows = reference["seam_0_8"]["reference_rows"]
    if len(rows) != 2 or any(row.get("axis") != "internal_tile_seam_bins" for row in rows):
        raise Stage3PilotEvidenceError("frozen seam reference requires the two internal-seam bins")
    points = sum(float(row["mean_detections"]) * int(row["images"]) for row in rows)
    area = sum(float(row["mean_pixel_area"]) * int(row["images"]) for row in rows)
    density = points / area * 1e6 if area else 0.0
    if not math.isclose(density, float(reference["seam_0_8"]["reference_density_per_megapixel"]),
                        rel_tol=0, abs_tol=0.1):
        raise Stage3PilotEvidenceError("frozen reference seam point/area totals do not match its density")
    return {"points": points, "area": area, "density_per_megapixel": density}

def _recompute_seam(manifest: dict[str, Any], comparison_ids: list[str],
                    exports: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    point_total = 0
    area_total = 0
    for image_id in comparison_ids:
        export = exports[image_id]
        measured = _seam_row(export, float(manifest["generation_threshold"]))
        point_total += measured["points_0_8"]
        area_total += measured["area_0_8"]
        rows.append({"image_id": image_id, "image_hw": list(export["source_hw_tuple"]),
                     "tile_origins_yx": measured["tile_origins_yx"],
                     "points_0_4": measured["points_0_4"], "area_0_4": measured["area_0_4"],
                     "points_4_8": measured["points_4_8"], "area_4_8": measured["area_4_8"]})
    return {"points": point_total, "area": area_total,
            "density_per_megapixel": point_total / area_total * 1e6 if area_total else 0.0,
            "rows": rows}

def _black_fixture(fixture_id: str) -> tuple[np.ndarray, np.ndarray]:
    width = 320
    height = 240
    border, value = (8, 0.0) if fixture_id == "black_frame_8" else (17, 0.0)
    if fixture_id not in {"black_frame_8", "black_frame_17"}:
        raise Stage3PilotEvidenceError("unknown frozen black-frame fixture")
    image = np.full((height, width), 0.5, dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    mask[:border] = mask[-border:] = True
    mask[:, :border] = mask[:, -border:] = True
    image[mask] = value
    return image, mask

def _formal_black_fixture(fixture_id: str) -> tuple[np.ndarray, np.ndarray]:
    image, mask = _black_fixture(fixture_id)
    # The frozen run quantizes to uint8 PNG before decoding RGB to gray.
    background = np.float32(128)
    image[~mask] = (background * np.float32(.2989) + background * np.float32(.5870)
                    + background * np.float32(.1140)) / np.float32(255)
    return image, mask



def _save_npz(path, **arrays):
    from ..teacher_data import _publish
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish(path, lambda stream: np.savez_compressed(stream, **arrays))
    return sha256_file(path)


def _save_export(path, model, image, image_id, image_sha, parent, config, threshold):
    from .stage3_pipeline import _export
    result = _export(model, image, image_id, config, threshold)
    result.update(tile_hw=TILE_HW, stride_hw=TILE_STRIDE_HW, profile_id=FORMAL_PILOT_PROFILE_ID)
    return _save_npz(path, image_id=np.asarray(image_id), image_sha256=np.asarray(image_sha),
        parent_checkpoint_sha256=np.asarray(parent), seed=np.int64(config["seed"]),
        teacher_protocol_id=np.asarray(TEACHER_PROTOCOL_ID), export_threshold=np.float64(threshold),
        exported_points=np.asarray(result["points"], dtype="<f4"),
        exported_scores=np.asarray(result["scores"], dtype="<f4"), **_candidate_arrays(result))


def _expected_files(cohorts):
    ref = cohorts.reference
    ids = ref["calibration_ids"] + ref["comparison_ids"]
    return ([f"exports/{i}.npz" for i in ids] +
            [f"labels/{i}.npz" for i in ref["comparison_ids"]] +
            [f"direct/{i}.npz" for _, i in PILOT_PARITY_IDS] +
            [f"h64/{i}.npz" for i in ref["homography64_ids"]] +
            [f"black/{i}.npz" for i in ("black_frame_8", "black_frame_17")])


def run_pilot(*, output, image_root, stage2_run, calibration, device="cuda", progress=None):
    """Produce the frozen 512-image pilot and its independent evidence."""
    from .stage3_pipeline import (_parent, _prepare_teacher, _calibration_receipts,
        _decode_teacher_input, _source_hash, _formal_cohorts)
    from .stage3_data import load_coco_stage3_cohorts, verify_coco_stage3_dataset
    from .stage3_recipe import resolve_stage3_recipe
    from ..teacher_data import _json_new, configure_device
    target = configure_device(device, formal=True)
    model, parent, selection = _parent(None, stage2_run, True)
    generation, retain = _calibration_receipts(calibration, parent, selection, True)
    cohorts = load_coco_stage3_cohorts()
    verify_coco_stage3_dataset(image_root, cohorts, progress=progress)
    cal, cmp, _, _ = _formal_cohorts(cohorts)
    rows = cohorts.pilot_image_rows()
    if generation["cohort_manifest_sha256"] != cohorts.manifest_sha256:
        raise ValueError("calibration cohort differs")
    config = resolve_stage3_recipe()
    model = _prepare_teacher(model, target)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    floor = GENERATION_CANDIDATE_FLOOR
    for image_id in progress_iter(cal + cmp, progress, "Stage 3 pilot: teacher exports", len(cal) + len(cmp)):
        row = rows[image_id]
        image = _decode_teacher_input(image_root, row).to(target)
        name = f"exports/{image_id}.npz"
        files[name] = _save_export(out / name, model, image, image_id, row["image_sha256"], parent, config, floor)
    threshold = generation["threshold"]
    for image_id in progress_iter(cmp, progress, "Stage 3 pilot: comparison labels", len(cmp)):
        row = rows[image_id]
        export = _load_export(out / f"exports/{image_id}.npz", expected_image_id=image_id,
            expected_image_sha256=row["image_sha256"], expected_parent_checkpoint_sha256=parent,
            expected_generation_threshold=floor, expected_tile_hw=TILE_HW, expected_stride_hw=TILE_STRIDE_HW)
        points, scores, _ = _merge_export(export, threshold)
        name = f"labels/{image_id}.npz"
        files[name] = _save_npz(out / name, points=points.astype(np.float32), scores=scores.astype(np.float32),
            coverage=export["coverage"], image_id=np.asarray(image_id),
            image_sha256=np.asarray(row["image_sha256"]), parent_checkpoint_sha256=np.asarray(parent),
            generation_threshold=np.float64(threshold))
    for _, image_id in progress_iter(PILOT_PARITY_IDS, progress, "Stage 3 pilot: direct parity exports", len(PILOT_PARITY_IDS)):
        row = rows[image_id]
        image = _decode_teacher_input(image_root, row).to(target)
        name = f"direct/{image_id}.npz"
        files[name] = _save_export(out / name, model, image, image_id, row["image_sha256"], parent, config, threshold)
    h64_images = cohorts.reference["homography64"]["images"]
    for fixed in progress_iter(h64_images, progress, "Stage 3 pilot: homography checks", len(h64_images)):
        image, _, digest, _ = _warp_h64_source(image_root, fixed)
        image_id = fixed["image_id"]
        name = f"h64/{image_id}.npz"
        files[name] = _save_export(out / name, model, torch.from_numpy(image).to(target),
                                   image_id, digest, parent, config, floor)
    black_fixtures = ("black_frame_8", "black_frame_17")
    for fixture in progress_iter(black_fixtures, progress, "Stage 3 pilot: black-frame checks", len(black_fixtures)):
        image, _ = _formal_black_fixture(fixture)
        name = f"black/{fixture}.npz"
        files[name] = _save_export(out / name, model, torch.from_numpy(image).to(target),
            "fixture_" + fixture, _hash_array(image.astype("<f4")), parent, config, floor)
    manifest = dict(schema="stage3_portable_pilot_manifest_v1", parent_checkpoint_sha256=parent,
        selection_sha256=selection, generation_sha256=generation["sha256"], retain_sha256=retain["sha256"],
        cohort_sha256=cohorts.manifest_sha256, reference_sha256=cohorts.reference_sha256,
        source_sha256=_source_hash(), recipe_sha256=sha256_value(config), files=files)
    manifest["sha256"] = sha256_value(manifest)
    _json_new(out / "manifest.json", manifest)
    if progress is not None:
        progress.note("Stage 3 pilot: replaying saved evidence and quality gates")
    metrics = _recompute_pilot(out, manifest, cohorts, image_root, generation, retain, parent, progress=progress)
    gate = evaluate_stage3_quality_gates(metrics)
    receipt = dict(schema="stage3_pilot_gate_receipt_v1", status="COMPLETED" if gate["status"] == "PASS" else "FAILED",
        profile_id=FORMAL_PILOT_PROFILE_ID, fixture_only=False, gate_source="phase10b1_pilot_completion_gate_v1",
        parent_checkpoint_sha256=parent, generation_calibration_receipt_sha256=generation["sha256"],
        retain_calibration_receipt_sha256=retain["sha256"], evidence_manifest_sha256=manifest["sha256"],
        metrics=metrics, gate_results=gate)
    receipt["sha256"] = sha256_value(receipt)
    _json_new(out / "pilot_gate_receipt.json", receipt)
    return {"status": receipt["status"], "gate_results": gate}


def _candidate_cache_record(export):
    return {"image_id": str(export["image_id"].item()), "candidates": export["candidates"],
            "origins": export["origins"], "source_hw": export["source_hw_tuple"],
            "tile_hw": export["tile_hw_tuple"], "cache_floor": float(export["cache_floor"].item()),
            "candidate_cache_sha256": str(export["candidate_cache_sha256"].item())}


def _recompute_pilot(root, manifest, cohorts, image_root, generation, retain, parent, progress=None):
    from .stage3_pipeline import _retain_views
    ref = cohorts.reference
    cal, cmp = ref["calibration_ids"], ref["comparison_ids"]
    rows = cohorts.pilot_image_rows()
    threshold = float(generation["threshold"])
    files = manifest["files"]
    expected = _expected_files(cohorts)
    if list(files) != expected and set(files) != set(expected):
        raise Stage3PilotEvidenceError("pilot evidence file set differs")
    for name in progress_iter(expected, progress, "Stage 3 pilot: checking evidence hashes", len(expected)):
        path = root / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != files[name]:
            raise Stage3PilotEvidenceError(f"pilot evidence file differs: {name}")
    exports = {}
    for image_id in progress_iter(cal + cmp, progress, "Stage 3 pilot: validating exports", len(cal) + len(cmp)):
        exports[image_id] = _load_export(root / f"exports/{image_id}.npz",
            expected_image_id=image_id, expected_image_sha256=rows[image_id]["image_sha256"],
            expected_parent_checkpoint_sha256=parent, expected_generation_threshold=GENERATION_CANDIDATE_FLOOR,
            expected_tile_hw=TILE_HW, expected_stride_hw=TILE_STRIDE_HW)
    caches = [_candidate_cache_record(exports[i]) for i in cal + cmp]
    gen = calibrate_generation_threshold(caches, calibration_ids=cal, comparison_ids=cmp,
        comparison_target_mean=ref["generation"]["comparison_reference_points_per_image"])
    for key, value in gen.items():
        if generation.get(key) != value:
            raise Stage3PilotEvidenceError(f"generation calibration replay differs: {key}")
    for image_id in progress_iter(cmp, progress, "Stage 3 pilot: validating comparison labels", len(cmp)):
        with np.load(root / f"labels/{image_id}.npz", allow_pickle=False) as archive:
            points, scores, _ = _merge_export(exports[image_id], threshold)
            if (str(archive["image_id"].item()) != image_id or
                    str(archive["image_sha256"].item()) != rows[image_id]["image_sha256"] or
                    str(archive["parent_checkpoint_sha256"].item()) != parent or
                    float(archive["generation_threshold"]) != threshold or
                    not np.array_equal(archive["points"], points.astype(np.float32)) or
                    not np.array_equal(archive["scores"], scores.astype(np.float32)) or
                    not np.array_equal(archive["coverage"], exports[image_id]["coverage"])):
                raise Stage3PilotEvidenceError(f"comparison label differs: {image_id}")
    parity = []
    for role, image_id in progress_iter(PILOT_PARITY_IDS, progress, "Stage 3 pilot: checking parity", len(PILOT_PARITY_IDS)):
        direct = _load_export(root / f"direct/{image_id}.npz", expected_image_id=image_id,
            expected_image_sha256=rows[image_id]["image_sha256"], expected_parent_checkpoint_sha256=parent,
            expected_generation_threshold=threshold, expected_tile_hw=TILE_HW, expected_stride_hw=TILE_STRIDE_HW)
        parity.append(_cache_direct_measure(exports[image_id], direct, threshold=threshold))
    a = _retain_views(image_root, cohorts.all_rows, caches, ref["calibration_retain_view_ids"],
                      threshold, 0, int(ref["cohort_source"]["retain_calibration_draw_offset"]), progress,
                      "Stage 3 pilot: replaying retain calibration")
    b = _retain_views(image_root, cohorts.all_rows, caches, ref["comparison_retain_view_ids"],
                      threshold, 0, int(ref["cohort_source"]["retain_comparison_draw_offset"]), progress,
                      "Stage 3 pilot: replaying retain comparison")
    from .stage3_teacher import RETAIN_REFERENCE_TARGET_FREEZE, RETAIN_COMPARISON_REFERENCE_FREEZE
    ret = calibrate_retain_threshold(a, calibration_ids=cal, comparison_ids=cmp,
        calibration_view_ids=ref["calibration_retain_view_ids"],
        comparison_view_ids=ref["comparison_retain_view_ids"], target_mean=RETAIN_REFERENCE_TARGET_FREEZE,
        comparison_target_mean=RETAIN_COMPARISON_REFERENCE_FREEZE, comparison_views=b)
    for key, value in ret.items():
        if retain.get(key) != value:
            raise Stage3PilotEvidenceError(f"retain calibration replay differs: {key}")
    total = {key: 0 for key in ("eligible", "matched_1", "matched_3", "error_count_le3", "squared_error_sum_le3")}
    rmses, hrows = [], []
    h64_images = ref["homography64"]["images"]
    for fixed in progress_iter(h64_images, progress, "Stage 3 pilot: replaying homography checks", len(h64_images)):
        image_id = fixed["image_id"]
        _, valid, digest, _ = _warp_h64_source(image_root, fixed)
        warp = _load_export(root / f"h64/{image_id}.npz", expected_image_id=image_id,
            expected_image_sha256=digest, expected_parent_checkpoint_sha256=parent,
            expected_generation_threshold=GENERATION_CANDIDATE_FLOOR,
            expected_tile_hw=TILE_HW, expected_stride_hw=TILE_STRIDE_HW)
        clean_xy, _, _ = _merge_export(exports[image_id], threshold)
        warp_xy, _, _ = _merge_export(warp, threshold)
        measured = _h64_pair_measure(clean_xy, warp_xy, np.asarray(fixed["matrix_forward_xy"], dtype=np.float64),
                                     np.ones(tuple(fixed["clean_hw"]), dtype=bool), valid)
        for direction in (measured["forward"], measured["reverse"]):
            for key in total:
                total[key] += direction[key]
        rmses.append(measured["image_rmse"])
        hrows.append({"image_id": image_id, **measured})
    eligible = total["eligible"]
    h_ref = ref["homography64"]["reference_metrics"]
    seam = _recompute_seam({"generation_threshold": threshold}, cmp, exports)
    seam_ref = _reference_seam_totals(ref)
    black = []
    baseline = {r["fixture"]: r for r in ref["black_frame"]}
    for fixture in ("black_frame_8", "black_frame_17"):
        image, mask = _formal_black_fixture(fixture)
        export = _load_export(root / f"black/{fixture}.npz", expected_image_id="fixture_" + fixture,
            expected_image_sha256=_hash_array(image.astype("<f4")), expected_parent_checkpoint_sha256=parent,
            expected_generation_threshold=GENERATION_CANDIDATE_FLOOR,
            expected_tile_hw=TILE_HW, expected_stride_hw=TILE_STRIDE_HW)
        points, _, _ = _merge_export(export, threshold)
        black.append({"fixture_id": fixture, **_black_frame_measure(points, mask, baseline[fixture])})
    identity = {key: parent for key in ("selection_parent_sha256", "teacher_parent_sha256",
        "initialization_parent_sha256", "candidate_checkpoint_sha256", "expected_candidate_checkpoint_sha256")}
    identity.update(selection_receipt_verified=True, selected_checkpoint_verified=True,
                    candidate_checkpoint_bytes_verified=True)
    return _pilot_quality_metrics_payload(profile_id=FORMAL_PILOT_PROFILE_ID, fixture_only=False,
        identity=identity, parity={k: all(p["points_exact"] and p["scores_exact"] for p in parity)
            for k in ("cache_to_direct_exact", "point_arrays_exact", "score_arrays_exact")},
        generation=dict(comparison_manifest_verified=True, comparison_order_verified=True,
            comparison_checkpoint_identity_verified=True, comparison_labels_and_scores_identity=True,
            calibration_relative_residual=gen["relative_residual"],
            comparison_relative_residual=gen["comparison_relative_residual"],
            calibration_images=128, comparison_images=384),
        retain=dict(calibration_relative_residual=ret["best"]["relative_residual"],
            comparison_relative_residual=ret["comparison_views"]["relative_residual"],
            comparison_empty_view_rate=ret["comparison_views"]["empty_view_rate"],
            calibration_views=252, comparison_views=764),
        homography=dict(reference_r1=h_ref["R1_pooled"], reference_r3=h_ref["R3_pooled"],
            reference_rmse=h_ref["matched_RMSE_mean_image"],
            candidate_r1=total["matched_1"] / eligible if eligible else 0.0,
            candidate_r3=total["matched_3"] / eligible if eligible else 0.0,
            candidate_rmse=equal_weight_image_rmse_mean(rmses), images=64, per_image=hrows),
        seam=dict(reference_0_8_points=seam_ref["points"], reference_0_8_pixel_area=seam_ref["area"],
            candidate_0_8_points=seam["points"], candidate_0_8_pixel_area=seam["area"],
            per_image=seam["rows"]), black_rows=black)


def verify_pilot(directory, *, calibration, image_root, stage2_run, progress=None):
    from .stage3_pipeline import (_parent, _calibration_receipts, _compatible_source_hashes)
    from .stage3_data import load_coco_stage3_cohorts
    from .stage3_recipe import resolve_stage3_recipe
    from ..teacher_data import _json_new
    _, parent, selection = _parent(None, stage2_run, True)
    gen, ret = _calibration_receipts(calibration, parent, selection, True)
    cohorts = load_coco_stage3_cohorts()
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    receipt = json.loads((root / "pilot_gate_receipt.json").read_text())
    expected = dict(schema="stage3_portable_pilot_manifest_v1", parent_checkpoint_sha256=parent,
        selection_sha256=selection, generation_sha256=gen["sha256"], retain_sha256=ret["sha256"],
        cohort_sha256=cohorts.manifest_sha256, reference_sha256=cohorts.reference_sha256,
        recipe_sha256=sha256_value(resolve_stage3_recipe()))
    if (any(manifest.get(k) != v for k, v in expected.items()) or
            manifest.get("source_sha256") not in _compatible_source_hashes() or
            manifest.get("sha256") != sha256_value({k:v for k,v in manifest.items() if k != "sha256"})):
        raise Stage3PilotEvidenceError("pilot manifest identity differs")
    metrics = _recompute_pilot(root, manifest, cohorts, image_root, gen, ret, parent, progress=progress)
    gate = evaluate_stage3_quality_gates(metrics)
    if (receipt.get("schema") != "stage3_pilot_gate_receipt_v1" or receipt.get("status") != "COMPLETED"
            or receipt.get("profile_id") != FORMAL_PILOT_PROFILE_ID or receipt.get("fixture_only") is not False
            or receipt.get("gate_source") != "phase10b1_pilot_completion_gate_v1"
            or receipt.get("parent_checkpoint_sha256") != parent
            or receipt.get("generation_calibration_receipt_sha256") != gen["sha256"]
            or receipt.get("retain_calibration_receipt_sha256") != ret["sha256"]
            or receipt.get("evidence_manifest_sha256") != manifest["sha256"]
            or receipt.get("metrics") != metrics or receipt.get("gate_results") != gate or gate["status"] != "PASS"
            or receipt.get("sha256") != sha256_value({k:v for k,v in receipt.items() if k != "sha256"})):
        raise Stage3PilotEvidenceError("pilot recomputation did not verify all 13 gates")
    return receipt
