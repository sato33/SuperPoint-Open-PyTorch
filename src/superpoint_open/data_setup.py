"""Read-only inspection of external dataset layouts."""
from pathlib import Path

from .storage import sha256_file
from typing import Any
from .paths import DatasetPaths, RepositoryPaths
from .cli_progress import progress_iter


def verify_evaluation_dataset(paths: DatasetPaths | RepositoryPaths, name: str, progress=None) -> dict[str, Any]:
    """Run the same full inventory checks used by evaluation, without inference."""
    from .evaluation_datasets import hpatches_pairs, megadepth_pairs, scannet_pairs
    if name == "hpatches":
        pairs, identity = hpatches_pairs(paths, verify_all=True, fixed=True, progress=progress)
        return {"dataset": name, "status": "VERIFIED", "sequences": identity["sequences"],
                "pairs": len(pairs), "file_hashes_sha256": identity["file_hashes_sha256"]}
    if name == "megadepth":
        pairs, identity = megadepth_pairs(paths, verify_all=True, fixed=True, progress=progress)
        return {"dataset": name, "status": "VERIFIED", "pairs": len(pairs),
                "views": identity["views"], "pair_file_sha256": identity["pair_file_sha256"],
                "views_file_sha256": identity["views_file_sha256"],
                "image_hashes_sha256": identity["image_hashes_sha256"]}
    if name == "scannet":
        root = paths.external_dataset_root("scannet")
        if root is None:
            raise ValueError("ScanNet data is missing")
        pair_file = root / "pairs_calibrated.txt"
        if pair_file.is_symlink() or (pair_file.exists() and not pair_file.is_file()):
            raise ValueError("ScanNet pair list must be a regular file")
        if not pair_file.exists():
            from .scannet_export import validate_scene
            scenes = sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("scene"))
            if not scenes:
                raise ValueError("no processed ScanNet scenes were found")
            scene_checks = [validate_scene(scene, progress=progress) for scene in progress_iter(
                scenes, progress, "Validating ScanNet scenes", len(scenes))]
            frame_count = sum(item["frames"] for item in scene_checks)
            return {"dataset": name, "status": "EXPORTED_NO_PAIR_LIST",
                    "scenes": len(scenes), "frames": frame_count,
                    "valid_poses": sum(item["valid_poses"] for item in scene_checks),
                    "invalid_tracking_poses": sum(item["invalid_poses"] for item in scene_checks),
                    "message": "Processed scenes are valid. Evaluation still needs an authorized fixed pairs_calibrated.txt or a custom pair list."}
        from .evaluation_datasets import SCANNET_PAIRS_SHA256
        exact_fixed = sha256_file(pair_file) == SCANNET_PAIRS_SHA256
        pairs, identity = scannet_pairs(paths, verify_all=True, fixed=exact_fixed, progress=progress)
        if not pairs:
            raise ValueError("ScanNet pair list contains no pairs")
        return {"dataset": name, "status": "VERIFIED_FIXED" if exact_fixed else "VERIFIED_CUSTOM",
                "pairs": len(pairs), "fixed_pair_sha256_match": exact_fixed,
                "pair_file_sha256": identity["pair_file_sha256"]}
    raise ValueError(f"unsupported evaluation dataset: {name}")


def _is_directory(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()

def _is_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()

def inspect_dataset(paths: DatasetPaths, name: str, source: dict[str, Any], progress=None) -> dict[str, Any]:
    candidate = paths.dataset(name)
    try:
        root = paths.external_dataset_root(name)
    except (OSError, ValueError) as error:
        return {"dataset": name, "status": "INVALID_PATH", "message": str(error), "path": f"data/{name}"}
    if root is None:
        return {
            "dataset": name,
            "status": "MISSING",
            "message": "Dataset is missing. This inspection can still record the current data state.",
            "path": f"data/{name}",
            "source_version": source["version"],
            "acquisition": "automatic" if source["auto_download"] else "manual",
        }

    entry: dict[str, Any] = {
        "dataset": name,
        "path": f"data/{name}",
        "resolved_path": str(root),
        "source_version": source["version"],
        "external_symlink": candidate.is_symlink(),
        "symlink_target": str(candidate.readlink()) if candidate.is_symlink() else None,
        "read_only_check": "read-only metadata inspection; no image hashes computed",
    }
    if name == "coco":
        image_dir = root / "train2014"
        if _is_directory(image_dir):
            first = None
            count = 0
            for item in progress_iter(image_dir.glob("*.jpg"), progress, "Inspecting COCO image files"):
                if _is_file(item):
                    first = first or item
                    count += 1
            entry["status"] = "PRESENT_LAYOUT_MATCH" if first else "INCOMPLETE"
            entry["train2014_sample"] = first.name if first else None
            entry["train_images"] = count
            entry["message"] = "COCO 2014 training image directory found; full split integrity is not checked." if first else "train2014 exists but contains no top-level JPG images."
        else:
            entry.update(status="INCOMPLETE", message="COCO root exists but train2014/ is missing.")
    elif name == "hpatches":
        sequence_dirs = [item for item in root.iterdir() if _is_directory(item) and (item.name.startswith("i_") or item.name.startswith("v_"))]
        valid = [item for item in sequence_dirs if _is_file(item / "1.ppm") and _is_file(item / "H_1_2")]
        entry["sequence_directories"] = len(sequence_dirs)
        entry["sequences_with_image_and_homography"] = len(valid)
        entry["status"] = "PRESENT_LAYOUT_MATCH" if valid and len(valid) == len(sequence_dirs) else "INCOMPLETE"
        entry["message"] = "HPatches sequence layout is recognizable; protocol cohort and file completeness are not verified." if entry["status"] == "PRESENT_LAYOUT_MATCH" else "Some or all HPatches sequences lack expected image/homography metadata."
    elif name == "megadepth":
        required = (root / "images", root / "pairs.txt", root / "views.txt")
        present = [_is_directory(required[0]), _is_file(required[1]), _is_file(required[2])]
        entry["images_directory"] = present[0]
        for label, path, exists in (("pair_lines", required[1], present[1]),
                                    ("camera_lines", required[2], present[2])):
            if exists:
                with path.open(encoding="utf-8") as stream:
                    entry[label] = sum(1 for line in stream
                                       if line.strip() and not line.lstrip().startswith("#"))
            else:
                entry[label] = None
        entry["status"] = "PRESENT_LAYOUT_MATCH" if all(present) else "INCOMPLETE"
        entry["message"] = "MegaDepth-1500 paths are present; camera and known hashes require --verify-evaluation megadepth." if all(present) else "MegaDepth-1500 requires images/, pairs.txt and views.txt."
    elif name == "scannet":
        scenes = [item for item in root.iterdir() if _is_directory(item) and item.name.startswith("scene")]
        raw_scenes = [item for item in scenes if _is_file(item / f"{item.name}.sens")]
        processed_scenes = [
            item for item in scenes
            if all(_is_directory(item / kind) for kind in ("color", "depth", "pose", "intrinsic"))
        ]
        entry["scene_directories"] = len(scenes)
        entry["raw_sensor_scenes"] = len(raw_scenes)
        entry["processed_scenes"] = len(processed_scenes)
        if len(raw_scenes) >= 1500:
            entry["status"] = "PRESENT_LAYOUT_MATCH"
            entry["message"] = "Raw ScanNet scene structure is present; agreement and formal cohort membership are not verified."
        elif processed_scenes:
            entry["status"] = "LOCAL_DERIVED_SUBSET"
            entry["message"] = "Processed ScanNet scene subset found. Fixed-pair evaluation additionally requires an authorized pairs_calibrated.txt."
        else:
            entry["status"] = "INCOMPLETE"
            entry["message"] = "ScanNet root does not match the raw or recognized processed-scene structure."
    return entry
