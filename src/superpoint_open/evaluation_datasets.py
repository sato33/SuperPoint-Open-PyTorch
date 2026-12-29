"""Fixed, read-only dataset adapters for the public evaluation runners.

No dataset files are copied into the checkout. The adapters enumerate the
locked local assets, compute content identities, and fail closed on order,
camera, GT, or path mismatches.
"""
from __future__ import annotations

import hashlib
import json
import math
from itertools import takewhile
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import torch
import numpy as np

from .evaluation import (EvaluationError, canonical_sha256, load_gray_u8,
                         sha256_file)
from .paths import RepositoryPaths
from .cli_progress import progress_iter


HPATCHES_PROTOCOL_REFERENCE_SHA256 = "5be43b5495e95c9175856a37dcbfbdcb4563122f14e4eacef9b5cd0af3ac2c24"
HPATCHES_FILE_HASHES_SHA256 = "cf64c6fc6dd10893d440c442ba9fc61b726870f5d2795b744d396b90ffb4b4a1"
MEGA_PAIRS_SHA256 = "fa1491be3c6c7819db3bc1aef18283e552c98bba4ff4953919cc233a1cc1ac71"
MEGA_VIEWS_SHA256 = "1a8ebb4c378238ca5affbee7de6dd0f56c8b7135e3c93459a90703e34340a564"
MEGA_IMAGE_HASHES_SHA256 = "2cad9aea70d3337a1dfc33b5715dedf3d06a98d2080b8c129bdc243339396786"
SCANNET_PAIRS_SHA256 = "90c3b1e7f9ea3d6cb21796237039d2e7da62da55198b8359a560c1b99d61da83"
SCANNET_IMAGE_HASHES_SHA256 = "a704aa05301a782ef09d3abeae1507477689c2b2b4f2343175875661ee07df29"


def _json_sha(value: Any) -> str:
    return canonical_sha256(value)


def _safe_child(root: Path, relative: str) -> Path:
    rel = PurePosixPath(relative)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise EvaluationError(f"invalid dataset-relative path: {relative!r}")
    path = root.joinpath(*rel.parts)
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise EvaluationError(f"dataset child symlink is forbidden: {relative}")
    try:
        if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
            raise EvaluationError(f"dataset path escapes root: {relative}")
    except OSError as error:
        raise EvaluationError(f"dataset file is missing: {relative}") from error
    if not path.is_file():
        raise EvaluationError(f"dataset path is not a file: {relative}")
    return path


def _sha_mapping(mapping: dict[str, str]) -> str:
    return _json_sha({key: mapping[key] for key in sorted(mapping)})


def hpatches_pairs(paths: RepositoryPaths, *, verify_all: bool = True, limit=None, fixed=True,
                   progress=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = paths.external_dataset_root("hpatches")
    if root is None:
        raise EvaluationError("HPatches dataset link is not configured")
    sequences = sorted(path.name for path in root.iterdir()
                       if path.is_dir() and not path.name.startswith(".") and (not fixed or path.name.startswith(("i_", "v_"))))
    if fixed and (len(sequences) != 116 or sum(name.startswith("i_") for name in sequences) != 57
            or sum(name.startswith("v_") for name in sequences) != 59):
        raise EvaluationError("HPatches fixed sequence inventory must be 57 illumination + 59 viewpoint")
    hashes: dict[str, str] = {}
    pairs: list[dict[str, Any]] = []
    if not fixed and limit is not None:
        # The final sequence may be partial. Keep the original pair-limit stop rule.
        work = takewhile(lambda _: len(pairs) < limit, sequences)
        total = None
    else:
        work, total = sequences, len(sequences)
    for sequence in progress_iter(work, progress, "Checking HPatches sequences", total):
        image_paths = {}
        image_numbers = range(1, 7) if fixed else [1, *range(2, min(6, 1 + (limit - len(pairs) if limit else 5)) + 1)]
        for image_number in image_numbers:
            relative = f"{sequence}/{image_number}.ppm"
            path = _safe_child(root, relative)
            digest = sha256_file(path)
            hashes[relative] = digest
            if verify_all:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None or image.dtype != np.uint8 or image.ndim != 3:
                    raise EvaluationError(f"HPatches image failed decode: {relative}")
            image_paths[image_number] = (path, digest)
        for image_number in list(image_numbers)[1:]:
            gt_relative = f"{sequence}/H_1_{image_number}"
            gt_path = _safe_child(root, gt_relative)
            gt_hash = sha256_file(gt_path)
            hashes[gt_relative] = gt_hash
            matrix = np.loadtxt(gt_path, dtype=np.float64)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or np.linalg.matrix_rank(matrix / np.max(np.abs(matrix)), tol=1e-12) != 3):
                raise EvaluationError(f"HPatches GT is invalid: {gt_relative}")
            if image_number == 2:
                # Image 1 is the reference; validate the source corner convention.
                pass
            p0, sha0 = image_paths[1]
            p1, sha1 = image_paths[image_number]
            pairs.append({"pair_id": len(pairs), "sequence": sequence,
                          "image": image_number, "alteration": sequence[0],
                          "image0": f"{sequence}/1", "image1": f"{sequence}/{image_number}",
                          "image0_path": p0, "image1_path": p1,
                          "image0_sha256": sha0, "image1_sha256": sha1,
                          "gt_path": gt_path, "gt_relative_path": gt_relative,
                          "gt_sha256": gt_hash, "homography_original": matrix})
    if fixed and (len(pairs) != 580 or len({p[k] for p in pairs for k in ("image0", "image1")}) != 696):
        raise EvaluationError("HPatches fixed pair/view inventory is not 580/696")
    file_hashes_sha = _sha_mapping(hashes)
    if fixed and file_hashes_sha != HPATCHES_FILE_HASHES_SHA256:
        raise EvaluationError("HPatches locked 1,392-file inventory SHA differs from Phase 14D")
    identity_rows = [{k: pair[k] for k in ("pair_id", "sequence", "image", "image0", "image1",
                     "image0_sha256", "image1_sha256", "gt_sha256")} for pair in pairs]
    if not pairs:
        raise EvaluationError("no HPatches pairs found")
    identity = {"dataset_id": "hpatches_v1" if fixed else "custom_hpatches", "protocol_id": "legacy_global_v2",
                "sequences": len({p["sequence"] for p in pairs}),
                "illumination_sequences": len({p["sequence"] for p in pairs if p["alteration"] == "i"}),
                "viewpoint_sequences": len({p["sequence"] for p in pairs if p["alteration"] == "v"}),
                "pairs": len(pairs), "unique_views": len({p[k] for p in pairs for k in ("image0", "image1")}),
                "file_hashes_sha256": file_hashes_sha,
                "ordered_pair_identity_sha256": _json_sha(identity_rows),
                "protocol_reference_sha256": HPATCHES_PROTOCOL_REFERENCE_SHA256,
                "dataset_root": str(root)}
    return pairs, identity


def _parse_colmap_view(tokens: list[str]) -> dict[str, Any]:
    if len(tokens) < 17:
        raise EvaluationError("malformed MegaDepth views.txt row")
    name = tokens[0]
    vals = np.asarray([float(v) for v in tokens[1:13]], dtype=np.float64)
    rotation, translation = vals[:9].reshape(3, 3), vals[9:12]
    model, width, height = tokens[13], int(tokens[14]), int(tokens[15])
    params = np.asarray([float(v) for v in tokens[16:]], dtype=np.float64)
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        if len(params) != (4 if model == "SIMPLE_RADIAL" else 3):
            raise EvaluationError(f"invalid COLMAP {model} parameter count")
        f, cx, cy = params[:3]
        K = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]], dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)
        if model == "SIMPLE_RADIAL":
            dist[0] = params[3]
    elif model == "PINHOLE" and len(params) == 4:
        fx, fy, cx, cy = params
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)
    elif model == "OPENCV" and len(params) == 8:
        fx, fy, cx, cy, k1, k2, p1, p2 = params
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=np.float64)
        dist = np.array([k1, k2, p1, p2], dtype=np.float64)
    elif model == "RADIAL" and len(params) == 5:
        f, cx, cy, k1, k2 = params
        K = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]], dtype=np.float64)
        dist = np.array([k1, k2, 0., 0.], dtype=np.float64)
    else:
        raise EvaluationError(f"unsupported COLMAP camera model or parameters: {model}")
    if (min(width, height) <= 0 or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all() or not np.isfinite(K).all()
            or not np.isfinite(dist).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or np.linalg.det(K) <= 0
            or np.max(np.abs(rotation @ rotation.T - np.eye(3))) > 2e-2
            or not 0.95 <= np.linalg.det(rotation) <= 1.05):
        raise EvaluationError(f"invalid MegaDepth camera or pose: {name}")
    return {"name": name, "R_w2cam": rotation, "t_w2cam": translation,
            "K": K, "dist": dist, "width": width, "height": height,
            "camera_model": model}


def megadepth_pairs(paths: RepositoryPaths, *, verify_all: bool = True, limit=None, fixed=True,
                    progress=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = paths.external_dataset_root("megadepth")
    if root is None:
        raise EvaluationError("MegaDepth dataset link is not configured")
    views_file, pair_file = root / "views.txt", root / "pairs.txt"
    if (views_file.is_symlink() or pair_file.is_symlink() or
            not views_file.is_file() or not pair_file.is_file() or
            not (root / "images").is_dir() or (root / "images").is_symlink()):
        raise EvaluationError("MegaDepth-1500 requires images/, views.txt, and pairs.txt")
    view_records: dict[str, dict[str, Any]] = {}
    image_hashes: dict[str, str] = {}
    depth_count = missing_depth_count = 0
    pair_lines = [line.strip() for line in pair_file.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")]
    if not fixed and limit is not None:
        pair_lines = pair_lines[:limit]
    required = {name for line in pair_lines for name in line.split()}
    view_lines = views_file.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(progress_iter(view_lines, progress, "Checking MegaDepth views", len(view_lines)), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not fixed and line.split()[0] not in required:
            continue
        view = _parse_colmap_view(line.split())
        name = view["name"]
        if not fixed and name not in required:
            continue
        if name in view_records:
            raise EvaluationError(f"duplicate MegaDepth view: {name}")
        image_path = _safe_child(root / "images", name)
        digest = sha256_file(image_path)
        if verify_all:
            image = load_gray_u8(image_path, expected_sha256=digest)
            if (image.shape[1], image.shape[0]) != (view["width"], view["height"]):
                raise EvaluationError(f"MegaDepth image/camera dimensions differ: {name}")
        depth_rel = str(PurePosixPath(name).with_suffix(".h5"))
        depth_path = root / "depths" / Path(*PurePosixPath(depth_rel).parts)
        has_depth = depth_path.is_file() and not depth_path.is_symlink()
        depth_count += int(has_depth)
        missing_depth_count += int(not has_depth)
        view_records[name] = {**view, "image_path": image_path, "image_sha256": digest,
                              "depth_path": depth_path if has_depth else None,
                              "depth_available": has_depth}
        image_hashes[name] = digest
    pairs = []
    seen = set()
    for line_number, line in enumerate(progress_iter(pair_lines, progress, "Checking MegaDepth pairs", len(pair_lines)), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 2 or tokens[0] not in view_records or tokens[1] not in view_records:
            raise EvaluationError(f"malformed or unresolved MegaDepth pair at line {line_number}")
        image0, image1 = tokens
        if image0 == image1 or (image0, image1) in seen:
            raise EvaluationError(f"self or duplicate MegaDepth pair at line {line_number}")
        seen.add((image0, image1))
        parts0, parts1 = PurePosixPath(image0).parts, PurePosixPath(image1).parts
        if fixed and (len(parts0) < 2 or len(parts1) < 2 or parts0[0] != parts1[0] or parts0[0] not in ("0015", "0022")):
            raise EvaluationError("MegaDepth pair has an invalid reconstruction identity")
        view0, view1 = view_records[image0], view_records[image1]
        relative_R = view1["R_w2cam"] @ view0["R_w2cam"].T
        relative_t = view1["t_w2cam"] - relative_R @ view0["t_w2cam"]
        pair_sha = _json_sha({"image0": image0, "image1": image1})
        pairs.append({"pair_id": len(pairs), "image0": image0, "image1": image1,
                      "image0_path": view0["image_path"], "image1_path": view1["image_path"],
                      "image0_sha256": view0["image_sha256"], "image1_sha256": view1["image_sha256"],
                      "view0": view0, "view1": view1, "scene_id": parts0[0],
                      "R_gt": relative_R, "t_gt": relative_t, "pair_sha256": pair_sha,
                      "gt_sha256": _json_sha({"R": relative_R.tolist(), "t": relative_t.tolist()})})
    if fixed and (len(pairs) != 1500 or len(view_records) < 806):
        raise EvaluationError("MegaDepth fixed pair/view count differs from 1,500 / 806")
    pair_sha = sha256_file(pair_file)
    views_sha = sha256_file(views_file)
    images_sha = _sha_mapping(image_hashes)
    if fixed and (pair_sha != MEGA_PAIRS_SHA256 or views_sha != MEGA_VIEWS_SHA256 or images_sha != MEGA_IMAGE_HASHES_SHA256):
        raise EvaluationError("MegaDepth fixed pair, camera, or image inventory differs from Phase 14D")
    scenes = {sid: sum(pair["scene_id"] == sid for pair in pairs) for sid in sorted({p["scene_id"] for p in pairs})}
    if fixed and scenes != {"0015": 600, "0022": 900}:
        raise EvaluationError("MegaDepth fixed reconstruction pair order/count mismatch")
    identity = {"dataset_id": "megadepth1500", "protocol_id": "pose_depth_exact_pixel_center_v3_20261122",
                "pairs": len(pairs), "views": len(view_records), "unique_pair_images": len(image_hashes),
                "pair_file_sha256": pair_sha, "views_file_sha256": views_sha,
                "image_hashes_sha256": images_sha, "reconstruction_pair_counts": scenes,
                "depth_files_present_for_views": depth_count,
                "depth_files_missing_for_views": missing_depth_count,
                "depth_role": "not consumed by MegaDepth pose v3; camera and relative pose come from views.txt",
                "bootstrap_unit": "fixed pair_id; not an unseen-scene CI", "dataset_root": str(root)}
    return pairs, identity


def scannet_pairs(paths: RepositoryPaths, *, verify_all: bool = True, limit=None, fixed=True,
                  progress=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = paths.external_dataset_root("scannet")
    if root is None:
        raise EvaluationError("ScanNet dataset link is not configured")
    pair_file = root / "pairs_calibrated.txt"
    if pair_file.is_symlink() or not pair_file.is_file():
        raise EvaluationError("ScanNet pairs_calibrated.txt is missing")
    rows = []
    image_hashes: dict[str, str] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    calibration_cache: dict[str, dict[str, np.ndarray]] = {}
    depth_hashes: dict[str, str] = {}
    depth_intrinsic_hashes: dict[str, str] = {}
    pose_hashes: dict[str, str] = {}
    scenes = set()
    pair_lines = pair_file.read_text(encoding="utf-8").splitlines()
    if not fixed:
        pair_lines = [line for line in pair_lines if line.strip()]
        if limit is not None:
            pair_lines = pair_lines[:limit]
    for pair_id, raw_line in enumerate(progress_iter(pair_lines, progress, "Checking ScanNet pairs", len(pair_lines))):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 36:
            raise EvaluationError(f"ScanNet pair {pair_id} must contain 36 fields")
        name0, name1 = tokens[:2]
        values = np.asarray(tokens[2:], dtype=np.float64)
        if not np.isfinite(values).all():
            raise EvaluationError(f"ScanNet pair {pair_id} has nonfinite camera/pose metadata")
        K0, K1 = values[:9].reshape(3, 3), values[9:18].reshape(3, 3)
        T01 = values[18:].reshape(4, 4)
        parts0, parts1 = PurePosixPath(name0).parts, PurePosixPath(name1).parts
        if (len(parts0) != 3 or len(parts1) != 3 or parts0[0] != parts1[0]
                or parts0[1] != "color" or parts1[1] != "color"
                or not np.allclose(T01[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
                or not np.allclose(T01[:3, :3] @ T01[:3, :3].T, np.eye(3), atol=2e-3)
                or not 0.99 <= np.linalg.det(T01[:3, :3]) <= 1.01):
            raise EvaluationError(f"ScanNet pair {pair_id} has invalid scene, path, or rigid transform")
        scene_id = parts0[0]
        scenes.add(scene_id)
        views = []
        for name, K in ((name0, K0), (name1, K1)):
            image_path = _safe_child(root, name)
            if name not in image_hashes:
                digest = sha256_file(image_path)
                if verify_all:
                    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    if image is None or image.dtype != np.uint8 or image.ndim != 3:
                        raise EvaluationError(f"ScanNet RGB image failed decode: {name}")
                    image_sizes[name] = tuple(map(int, image.shape[:2]))
                    if min(image_sizes[name]) <= 0:
                        raise EvaluationError(f"ScanNet RGB image has invalid dimensions: {name}")
                image_hashes[name] = digest
            if scene_id not in calibration_cache:
                intrinsic_path = _safe_child(root, f"{scene_id}/intrinsic/intrinsic_color.txt")
                intrinsic_depth_path = _safe_child(root, f"{scene_id}/intrinsic/intrinsic_depth.txt")
                extrinsic_color_path = _safe_child(root, f"{scene_id}/intrinsic/extrinsic_color.txt")
                extrinsic_depth_path = _safe_child(root, f"{scene_id}/intrinsic/extrinsic_depth.txt")
                K_scene = np.loadtxt(intrinsic_path, dtype=np.float64).reshape(-1, 4)[:3, :3]
                K_depth_full = np.loadtxt(intrinsic_depth_path, dtype=np.float64).reshape(4, 4)
                K_depth = K_depth_full[:3, :3]
                E_color = np.loadtxt(extrinsic_color_path, dtype=np.float64).reshape(4, 4)
                E_depth = np.loadtxt(extrinsic_depth_path, dtype=np.float64).reshape(4, 4)
                T_color_depth = np.linalg.inv(E_color) @ E_depth
                if (not np.isfinite(K_scene).all() or not np.isfinite(K_depth).all()
                        or K_scene[0, 0] <= 0 or K_scene[1, 1] <= 0
                        or K_depth[0, 0] <= 0 or K_depth[1, 1] <= 0
                        or not np.allclose(T_color_depth, np.eye(4), rtol=0, atol=1e-8)):
                    raise EvaluationError(f"ScanNet camera/depth calibration is inconsistent: {scene_id}")
                depth_intrinsic_relative = f"{scene_id}/intrinsic/intrinsic_depth.txt"
                depth_intrinsic_hashes[depth_intrinsic_relative] = sha256_file(intrinsic_depth_path)
                calibration_cache[scene_id] = {"K": K_scene, "K_depth": K_depth,
                    "E_color": E_color, "E_depth": E_depth}
            # pairs_calibrated.txt stores the source K rounded to five decimals.
            if np.max(np.abs(K - calibration_cache[scene_id]["K"])) > 5.1e-3:
                raise EvaluationError(f"ScanNet pair intrinsics differ from scene calibration: {scene_id}")
            frame = Path(name).stem
            pose_path = _safe_child(root, f"{scene_id}/pose/{frame}.txt")
            pose = np.loadtxt(pose_path, dtype=np.float64).reshape(4, 4)
            if (not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
                    or np.linalg.det(pose[:3, :3]) <= 0):
                raise EvaluationError(f"ScanNet frame pose is invalid: {scene_id}/{frame}")
            if name not in image_sizes:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None or image.ndim != 3 or image.dtype != np.uint8:
                    raise EvaluationError(f"ScanNet RGB image failed decode: {name}")
                image_sizes[name] = tuple(map(int, image.shape[:2]))
            pose_hashes[f"{scene_id}/pose/{frame}.txt"] = sha256_file(pose_path)
            depth_rel = f"{scene_id}/depth/{frame}.png"
            depth_path = _safe_child(root, depth_rel)
            if depth_rel not in depth_hashes:
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth is None or depth.dtype != np.uint16 or depth.shape != (480, 640):
                    raise EvaluationError(f"ScanNet depth must be raw uint16 640x480 mm: {depth_rel}")
                depth_hashes[depth_rel] = sha256_file(depth_path)
            views.append({"image": name, "image_path": image_path,
                          "image_sha256": image_hashes[name], "K": K,
                          "rgb_size_hw": image_sizes[name],
                          "K_depth": calibration_cache[scene_id]["K_depth"],
                          "pose": pose, "pose_path": pose_path,
                          "depth_path": depth_path, "depth_sha256": depth_hashes[depth_rel]})
        pose_relative = np.linalg.inv(views[1]["pose"]) @ views[0]["pose"]
        if not np.allclose(T01, pose_relative, rtol=0, atol=2e-4):
            raise EvaluationError(f"ScanNet pair transform does not match frame poses: {pair_id}")
        pair_sha = hashlib.sha256(line.encode("utf-8")).hexdigest()
        gt_sha = _json_sha({"T01": T01.tolist()})
        rows.append({"pair_id": len(rows), "image0": name0, "image1": name1,
                     "image0_path": views[0]["image_path"], "image1_path": views[1]["image_path"],
                     "image0_sha256": views[0]["image_sha256"], "image1_sha256": views[1]["image_sha256"],
                     "view0": views[0], "view1": views[1], "scene_id": scene_id,
                     "K0": K0, "K1": K1, "K_depth": calibration_cache[scene_id]["K_depth"],
                     "T01": T01,
                     "pair_sha256": pair_sha, "gt_sha256": gt_sha})
    if fixed and (len(rows) != 1500 or len(scenes) != 100 or len(image_hashes) != 2596):
        raise EvaluationError("ScanNet fixed inventory differs from 1,500 pairs / 100 scenes / 2,596 images")
    pair_sha = sha256_file(pair_file)
    image_sha = _sha_mapping(image_hashes)
    if fixed and (pair_sha != SCANNET_PAIRS_SHA256 or image_sha != SCANNET_IMAGE_HASHES_SHA256):
        raise EvaluationError("ScanNet pair order or RGB identity differs from Phase 14D")
    identity = {"dataset_id": "scannet1500", "protocol_id": "pose_depth_exact_pixel_center_v3_20261122",
                "pairs": len(rows), "scenes": len(scenes), "unique_rgb_images": len(image_hashes),
                "pair_file_sha256": pair_sha, "image_hashes_sha256": image_sha,
                "pose_records": len(pose_hashes), "pose_records_sha256": _sha_mapping(pose_hashes),
                "depth_records": len(depth_hashes), "depth_records_sha256": _sha_mapping(depth_hashes),
                "depth_intrinsic_records": len(depth_intrinsic_hashes),
                "depth_intrinsic_records_sha256": _sha_mapping(depth_intrinsic_hashes),
                "rgb_dimensions": {f"{width}x{height}": count for (height, width), count in
                    sorted(__import__("collections").Counter(image_sizes.values()).items())},
                "depth_profile_id": "scannet_integer_mm_discontinuity_gt100mm_v2",
                "bootstrap_unit": "scene_id", "dataset_root": str(root)}
    return rows, identity


def coco_trajectory(paths: RepositoryPaths, *, verify_all: bool = False, limit: int | None = None,
                    progress=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = Path(__file__).parent / "recipes/cohorts/coco_stage2_trajectory_v1.csv"
    from .coco import load_coco_stage2_cohorts

    cohorts = load_coco_stage2_cohorts(getattr(paths, "_cohorts", None))
    rows = cohorts.trajectory[:limit]
    root = paths.image_root
    output = []
    for row in progress_iter(rows, progress, "Checking COCO trajectory images", len(rows)):
        path = _safe_child(root, row["relative_path"])
        if verify_all and sha256_file(path) != row["image_sha256"]:
            raise EvaluationError(f"fixed COCO trajectory image SHA mismatch: {row['image_id']}")
        H = np.asarray(json.loads(row["eval_homography_json"]), dtype=np.float64)
        if (H.shape != (3, 3) or not np.isfinite(H).all()
                or np.linalg.matrix_rank(H / np.max(np.abs(H)), tol=1e-12) != 3):
            raise EvaluationError(f"invalid fixed COCO homography: {row['image_id']}")
        output.append({**row, "path": path, "homography": H})
    identity = {"dataset_id": "coco_stage2_trajectory_v1", "pairs": len(output),
                "manifest_sha256": sha256_file(manifest),
                "ordered_identity_sha256": _json_sha([{k: r[k] for k in
                    ("image_id", "relative_path", "image_sha256", "eval_homography_f32le_sha256")} for r in rows]),
                "image_root": str(root)}
    return output, identity


def shapes_native120(paths: RepositoryPaths, *, limit=None, fixed=True, progress=None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve the independently generated Phase 8A.4 120x160 detector cohort."""
    root = paths.shapes_root("data/synthetic_shapes/native120") if hasattr(paths, "shapes_root") else paths.artifact_path("data/synthetic_shapes/native120")
    manifest = _safe_child(root, "data/independent_eval/manifest.json")
    expected_sha = "7864fb17cdbfa35117d23ea37e6a7a1c99363fe4b2c83c523bc21c74feb4172d"
    if fixed and sha256_file(manifest) != expected_sha:
        raise EvaluationError("Shapes native120 manifest differs from the frozen Phase 8A.4 cohort")
    cohort = json.loads(manifest.read_text(encoding="utf-8"))["cohorts"]["native120"]
    rows = []
    records = cohort["records"] if fixed or limit is None else cohort["records"][:limit]
    for item in progress_iter(records, progress, "Checking Shapes native120 inventory", len(records)):
        label = item["half_pixel_label"]
        image_path = _safe_child(root, item["image_path"])
        label_path = _safe_child(root, label["path"])
        if sha256_file(image_path) != item["image_sha256"] or sha256_file(label_path) != label["sha256"]:
            raise EvaluationError(f"Shapes native120 image or GT changed: {item['image_id']}")
        rows.append({"sample_id": item["image_id"], "image_path": image_path,
                     "gt_path": label_path, "image_sha256": item["image_sha256"],
                     "gt_sha256": label["sha256"], "gt_count": label["gt_count"]})
    if fixed and (len(rows) != 512 or len({row["sample_id"] for row in rows}) != 512):
        raise EvaluationError("Shapes native120 inventory must contain the 512 ordered independent IDs")
    return rows, {"dataset_id": "synthetic_shapes_native120_phase8a4", "images": len(rows),
                  "manifest_sha256": sha256_file(manifest), "size_hw": [120, 160]}


__all__ = ["hpatches_pairs", "megadepth_pairs", "scannet_pairs", "coco_trajectory",
           "HPATCHES_FILE_HASHES_SHA256", "MEGA_PAIRS_SHA256", "SCANNET_PAIRS_SHA256"]


def custom_coco_trajectory(paths, limit=None, progress=None):
    """Build a deterministic custom trajectory from only the requested images."""
    from .teachers import sample_ha_sequence
    from .geometry import sample_homography
    from .coco import HA_HOMOGRAPHY, INPUT_HW

    root = paths.image_root
    files = sorted(p for p in root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file())
    if limit is not None:
        files = files[:limit]
    if not files:
        raise EvaluationError("custom COCO trajectory needs images in the selected directory")
    rows = []
    seen = set()
    for path in progress_iter(files, progress, "Preparing custom COCO trajectory", len(files)):
        if path.is_symlink() or path.stem in seen:
            raise EvaluationError("custom image IDs must be unique regular files")
        seen.add(path.stem)
        _, seed, sequence_sha = sample_ha_sequence(path.stem, require_coco=False)
        generator = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**63 - 1))
        matrix = sample_homography(INPUT_HW, generator, **HA_HOMOGRAPHY).numpy().astype("<f4")
        rows.append({"image_id": path.stem, "relative_path": path.name, "path": path,
            "image_sha256": sha256_file(path), "ha_seed": str(seed),
            "homography_sequence_sha256": sequence_sha,
            "eval_homography_json": json.dumps(matrix.tolist()),
            "eval_homography_f32le_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
            "homography": matrix.astype(np.float64)})
    identity = {"dataset_id": "custom_coco_trajectory_v1", "pairs": len(rows),
                "ordered_identity_sha256": canonical_sha256([
                    {k: r[k] for k in ("image_id", "image_sha256", "eval_homography_f32le_sha256",
                                       "homography_sequence_sha256")} for r in rows])}
    return rows, identity
