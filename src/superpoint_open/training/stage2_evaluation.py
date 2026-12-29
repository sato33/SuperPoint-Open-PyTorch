"""Stage 2 fixed evaluation primitives."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping
import cv2
import numpy as np
import torch
from .._teacher_nms import ranked_box_nms
from ..coco import HA_HOMOGRAPHY, INPUT_HW, read_coco_stage2_image
from ..evaluation import (EvaluationError, STAGE2_SELECTION_PROTOCOL_ID, STAGE2_TRAJECTORY_PROTOCOL_ID,
    STAGE2_EDGE_PROTOCOL_ID, STAGE2_ARTIFICIAL_PROTOCOL_ID, canonical_sha256, countmatched_threshold,
    directional_repeatability, ranked_points, raw_score_map, resize_gray_long_edge)
from ..geometry import sample_homography, valid_mask, warp_image
from ..paths import validate_relative_path
from ..storage import sha256_file, sha256_value
from ..cli_progress import progress_iter
from ..teachers import POSITIVE_FP32_FLOOR, ha100_score_map, positive_nms_candidates, sample_ha_sequence
from .selection import ARTIFICIAL_CONDITIONS, ARTIFICIAL_THRESHOLDS, REQUIRED_EDGE_COHORTS, COHORT_LOCKS, COHORT_COUNTS

EDGE_POSITIVE_SCORE_FLOOR = POSITIVE_FP32_FLOOR

class Stage2EvaluationError(ValueError):
    pass

class Stage2Locations:
    def __init__(self, image_root, inventory_root, scannet_root=None, megadepth_root=None):
        self.image_root = Path(image_root).resolve()
        self.inventory_root = Path(inventory_root).resolve()
        self.scannet_root = Path(scannet_root).resolve() if scannet_root else None
        self.megadepth_root = Path(megadepth_root).resolve() if megadepth_root else None

    def artifact_path(self, relative):
        return self.inventory_root / Path(relative).name

    def external_dataset_root(self, dataset):
        if dataset == "coco":
            return self.image_root.parent
        return getattr(self, dataset + "_root")

def _positive_edge8_candidates(score_map: torch.Tensor, *, top_k: int = 2000
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Freeze positive-score filtering before NMS and the Top-K truncation."""
    if score_map.dtype != torch.float32 or score_map.ndim != 2 or type(top_k) is not int or top_k < 0:
        return ranked_points(score_map, nms_size=8, threshold=EDGE_POSITIVE_SCORE_FLOOR, top_k=top_k)
    points, scores = ranked_box_nms(score_map.detach().cpu().resolve_neg().numpy(),
                                   EDGE_POSITIVE_SCORE_FLOOR, size=8, top_k=top_k)
    if not np.isfinite(scores).all():
        raise EvaluationError("NMS produced invalid point or score arrays")
    return points.astype(np.float64), scores

def _model_device(model: torch.nn.Module | None) -> torch.device:
    if model is None:
        return torch.device("cpu")
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")

def _raw_fp32_score_map(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Run the native single-view evaluator with ambient autocast explicitly off."""
    with torch.autocast(device_type=image.device.type, enabled=False):
        return raw_score_map(model, image)

def _fixture_inventory() -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    height, width = INPUT_HW
    yy, xx = np.indices(INPUT_HW)
    edge = np.minimum.reduce((xx, width - 1 - xx, yy, height - 1 - yy))
    rows = []
    for border in range(1, 33):
        mask = edge < border
        image = np.full(INPUT_HW, 0.5, np.float32)
        image[mask] = 0.0
        rows.append((f"black_sweep_{border:02d}", image, mask, "black"))
    base = np.full(INPUT_HW, 0.5, np.float32)
    for border, value, name, kind in ((8, 0.0, "black_frame_8", "black"),
                                       (17, 0.0, "black_frame_17", "black"),
                                       (8, 1.0, "bright_frame_8", "bright"),
                                       (17, 1.0, "bright_frame_17", "bright")):
        image = base.copy()
        mask = np.zeros(INPUT_HW, bool)
        mask[:border] = mask[-border:] = True
        mask[:, :border] = mask[:, -border:] = True
        image[mask] = value
        rows.append((name, image, mask, kind))
    for name, thickness, value in (("diagonal_hard", 4, 0.0), ("diagonal_soft", 10, 0.25)):
        image = base.copy()
        mask = np.zeros(INPUT_HW, np.uint8)
        cv2.line(mask, (12, 12), (width - 13, height - 13), 1, thickness=thickness)
        mask = mask.astype(bool)
        image[mask] = value
        rows.append((name, image, mask, "diagonal"))
    if tuple(row[0] for row in rows) != ARTIFICIAL_CONDITIONS:
        raise Stage2EvaluationError("frozen artificial-boundary fixture order changed")
    return rows

def _artificial_ha_sequence(fixture_id: str) -> tuple[torch.Tensor, str]:
    raw = hashlib.sha256(f"0:phase8b1-boundary:{fixture_id}:0:0".encode()).digest()[:8]
    seed = int.from_bytes(raw, "little") % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    transforms = torch.stack([sample_homography(INPUT_HW, generator, **HA_HOMOGRAPHY)
                              for _ in range(99)])
    return transforms, hashlib.sha256(transforms.numpy().tobytes(order="C")).hexdigest()

def _score_candidates(model: torch.nn.Module, image: torch.Tensor, transforms: torch.Tensor, *,
                      support: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    device = _model_device(model)
    if image is not None:
        image = image.to(device, memory_format=torch.channels_last)
    if transforms is not None:
        transforms = transforms.to(device)
    score_map, _ = ha100_score_map(model, image, transforms, microbatch=16, margin=3)
    ranked_map = score_map if support is None else score_map.masked_fill(
        ~torch.as_tensor(support, device=device), -1.0)
    points, scores = positive_nms_candidates(ranked_map)
    return (points.detach().cpu().numpy().astype(np.float64),
            scores.detach().cpu().numpy().astype(np.float32), score_map)

def _read_locked_edge_inventory(paths: Stage2Locations) -> dict[str, list[dict[str, str]]]:
    import csv

    cohort_path = paths.artifact_path("data/selection/phase9c/monitor_cohort.json")
    image_path = paths.artifact_path("data/selection/phase9c/monitor_image_sha256.csv")
    for path in (cohort_path, image_path):
        if sha256_file(path) != COHORT_LOCKS[path.name]:
            raise Stage2EvaluationError(f"fixed edge inventory digest mismatch: {path.name}")
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    by_group: dict[str, dict[str, str]] = {group: {} for group in REQUIRED_EDGE_COHORTS}
    with image_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["group"] in by_group:
                if row["image_id"] in by_group[row["group"]]:
                    raise Stage2EvaluationError("duplicate fixed edge inventory image ID")
                by_group[row["group"]][row["image_id"]] = row["image_sha256"]
    from ..coco import load_coco_stage2_cohorts
    fixed = load_coco_stage2_cohorts()
    forbidden = fixed.train_id_set | {r["image_id"] for r in fixed.main}
    output = {}
    for group in REQUIRED_EDGE_COHORTS:
        ids = cohort.get(group)
        if (not isinstance(ids, list) or len(ids) != COHORT_COUNTS[group] or len(ids) != len(by_group[group])
                or set(ids) != set(by_group[group]) or (group == "coco_monitor" and forbidden.intersection(ids))):
            raise Stage2EvaluationError(f"fixed edge cohort ledger is incomplete: {group}")
        output[group] = [{"image_id": image_id, "image_sha256": by_group[group][image_id]} for image_id in ids]
    return output

def _resolve_edge_image(paths: Stage2Locations, group: str, image_id: str) -> Path:
    dataset, subdir, suffix = (("coco", "train2014", ".jpg") if group == "coco_monitor" else
                               ("scannet", "", "") if group.startswith("scannet") else
                               ("megadepth", "images", ""))
    root = paths.external_dataset_root(dataset)
    if root is None:
        raise Stage2EvaluationError(f"fixed edge dataset is missing: {dataset}")
    relative = validate_relative_path(image_id + suffix)
    target = (paths.image_root if dataset == "coco" else root / subdir) / Path(*relative.parts)
    try:
        resolved = target.resolve(strict=True)
        if not resolved.is_relative_to(root.resolve()) or target.is_symlink() or not target.is_file():
            raise ValueError("not a regular file below the selected dataset root")
    except (OSError, ValueError) as error:
        raise Stage2EvaluationError(f"unsafe or missing fixed edge image: {group}/{image_id}") from error
    return target

def _trajectory_input(paths: Stage2Locations, row: dict[str, str], *,
                      device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    root = paths.external_dataset_root("coco")
    if root is None:
        raise Stage2EvaluationError("COCO fixed trajectory images are missing")
    path = paths.image_root / row["relative_path"]
    if path.is_symlink() or sha256_file(path) != row["image_sha256"]:
        raise Stage2EvaluationError(f"fixed trajectory image SHA mismatch: {row['image_id']}")
    image = read_coco_stage2_image(path)[None].to(device, memory_format=torch.channels_last)
    homography32 = np.asarray(json.loads(row["eval_homography_json"]), dtype="<f4")
    if hashlib.sha256(homography32.tobytes(order="C")).hexdigest() != row["eval_homography_f32le_sha256"]:
        raise Stage2EvaluationError(f"fixed homography identity mismatch: {row['image_id']}")
    matrix = homography32.astype(np.float64)
    homography = torch.from_numpy(homography32).to(device=image.device, dtype=torch.float32)
    warp = warp_image(image, homography)
    support = valid_mask(homography, INPUT_HW, 3)[0, 0].bool().cpu().numpy()
    return image, warp, matrix, support

def _trajectory_rows(model: torch.nn.Module, paths: Stage2Locations,
                     rows: tuple[dict[str, str], ...], threshold: float, progress=None) -> list[dict[str, Any]]:
    output = []
    for row in progress_iter(rows, progress, "Stage 2 candidate trajectory evaluation", len(rows)):
        image, warped, homography, support = _trajectory_input(paths, row)
        transforms, seed, sequence_sha = sample_ha_sequence(row["image_id"])
        if seed != int(row["ha_seed"]) or sequence_sha != row["homography_sequence_sha256"]:
            raise Stage2EvaluationError(f"frozen HA100 sequence identity mismatch: {row['image_id']}")
        clean_xy, clean_scores, _ = _score_candidates(model, image, transforms)
        warp_xy, warp_scores, _ = _score_candidates(model, warped, transforms, support=support)
        clean_xy = clean_xy[clean_scores >= threshold]
        warp_xy = warp_xy[warp_scores >= threshold]
        forward = directional_repeatability(clean_xy, warp_xy, homography,
                                            np.ones(INPUT_HW, bool), support)
        reverse = directional_repeatability(warp_xy, clean_xy, np.linalg.inv(homography),
                                            support, np.ones(INPUT_HW, bool))
        output.append({"image_id": row["image_id"], "image_sha256": row["image_sha256"],
                       "homography_sha256": row["eval_homography_f32le_sha256"],
                       "ha_sequence_sha256": sequence_sha,
                       "selected_count_clean": len(clean_xy), "selected_count_warp": len(warp_xy),
                       "directions": {"clean_to_warp": forward, "warp_to_clean": reverse}})
    return output

def _edge_rows(model: torch.nn.Module, paths: Stage2Locations,
               inventory: Mapping[str, list[dict[str, str]]], *,
               on_image: Callable[[str], None] | None = None, progress=None) -> list[dict[str, Any]]:
    output = []
    rows = [(group, row) for group in REQUIRED_EDGE_COHORTS for row in inventory[group]]
    for group, row in progress_iter(rows, progress, "Stage 2 candidate edge evaluation", len(rows)):
        path = _resolve_edge_image(paths, group, row["image_id"])
        if sha256_file(path) != row["image_sha256"]:
            raise Stage2EvaluationError(f"fixed edge image SHA mismatch: {group}/{row['image_id']}")
        original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if original is None or original.ndim != 2:
            raise Stage2EvaluationError(f"cannot decode fixed edge image: {group}/{row['image_id']}")
        resized, _ = resize_gray_long_edge(original, 640)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None]
        image = tensor.to(_model_device(model), memory_format=torch.channels_last)
        dense = _raw_fp32_score_map(model, image)
        height, width = resized.shape
        rounded, _ = _positive_edge8_candidates(dense, top_k=2000)
        rounded = np.rint(rounded).astype(np.int64, copy=False)
        distance = (np.minimum.reduce((rounded[:, 0], rounded[:, 1],
                                       width - 1 - rounded[:, 0], height - 1 - rounded[:, 1]))
                    if len(rounded) else np.empty(0, dtype=np.int64))
        counts = {}
        for k in (1000, 2000):
            selected = distance[:k]
            counts[f"top{k}"] = [int(np.count_nonzero(selected < 8)), int(len(selected))]
        output.append({"group": group, "image_id": row["image_id"], "image_sha256": row["image_sha256"],
                       "resized_hw": list(resized.shape), "score_map_sha256": hashlib.sha256(
                       dense.detach().cpu().numpy().astype("<f4", copy=False).tobytes()).hexdigest(), **counts})
        if on_image is not None:
            on_image(row["image_id"])
    return output

def _artificial_rows(model: torch.nn.Module, *,
                     fixture_condition_ids: tuple[str, ...] | None = None,
                     condition: str = "HA100",
                     on_image: Callable[[str], None] | None = None, progress=None) -> list[dict[str, Any]]:
    if condition not in ("HA100", "Native"):
        raise Stage2EvaluationError("unknown artificial-boundary detector condition")
    output = []
    inventory = _fixture_inventory()
    if fixture_condition_ids is not None:
        if (not fixture_condition_ids or len(set(fixture_condition_ids)) != len(fixture_condition_ids)
                or not set(fixture_condition_ids).issubset(ARTIFICIAL_CONDITIONS)):
            raise Stage2EvaluationError("fixture artificial-boundary condition subset is invalid")
        selected_ids = set(fixture_condition_ids)
        inventory = [row for row in inventory if row[0] in selected_ids]
    for fixture_id, image, mask, kind in progress_iter(
            inventory, progress, "Stage 2 candidate artificial-boundary evaluation", len(inventory)):
        ten = torch.from_numpy(image)[None, None].to(
            _model_device(model), memory_format=torch.channels_last)
        if condition == "HA100":
            transforms, transform_sha = _artificial_ha_sequence(fixture_id)
            points, scores, score_map = _score_candidates(model, ten, transforms)
        else:
            transform_sha = None
            score_map = _raw_fp32_score_map(model, ten)
            xy, values = positive_nms_candidates(score_map)
            points, scores = xy.detach().cpu().numpy(), values.detach().cpu().numpy()
        rounded = np.rint(points).astype(np.int64, copy=False)
        kernel = np.ones((9, 9), np.uint8)
        band = (cv2.dilate(mask.astype(np.uint8), kernel) > 0) & (
            cv2.dilate((~mask).astype(np.uint8), kernel) > 0)
        image_mask = band[rounded[:, 1], rounded[:, 0]] if len(rounded) else np.zeros(0, bool)
        for threshold in ARTIFICIAL_THRESHOLDS:
            selected = scores >= threshold
            xy = rounded[selected]
            inside = mask[xy[:, 1], xy[:, 0]] if len(xy) else np.zeros(0, bool)
            output.append({"condition_id": fixture_id, "condition_class": kind,
                           "threshold": threshold, "detections": int(selected.sum()),
                           "artifact_detections": int(inside.sum()),
                           "boundary_artifact_detections": int(image_mask[selected].sum()),
                           "image_sha256": hashlib.sha256(image.astype("<f4", copy=False).tobytes()).hexdigest(),
                           "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                           "ha_transform_sha256": transform_sha,
                           "score_map_sha256": hashlib.sha256(score_map.detach().cpu().numpy().astype(
                               "<f4", copy=False).tobytes()).hexdigest()})
        if on_image is not None:
            on_image(fixture_id)
    return output

def _candidate_summary(step: int, checkpoint_sha256: str, threshold: dict[str, Any],
                       trajectory: list[dict[str, Any]], edge_rows: list[dict[str, Any]],
                       artificial: list[dict[str, Any]], *, boundary_count_key: str = "artifact_detections") -> dict[str, Any]:
    directions = [direction for row in trajectory for direction in row["directions"].values()]
    eligible = sum(int(row["eligible"]) for row in directions)
    hits = sum(int(row["matched_3"]) for row in directions)
    error5 = sum(int(row["error_count_le5"]) for row in directions)
    error1 = sum(int(row["error_count_le1"]) for row in directions)
    squared = sum(float(row["squared_error_sum_le5"]) for row in directions)
    counts = {"eligible": eligible, "matched_3": hits, "error_count_le5": error5,
              "error_count_le1": error1, "squared_error_sum_le5": squared}
    fractions: dict[str, dict[str, float]] = {}
    edge_counts: dict[str, dict[str, list[list[int]]]] = {}
    for group in REQUIRED_EDGE_COHORTS:
        members = [row for row in edge_rows if row["group"] == group]
        edge_counts[group] = {}
        fractions[group] = {}
        for k in (1000, 2000):
            values = [row[f"top{k}"] for row in members]
            edge_counts[group][f"top{k}"] = values
            fractions[group][f"top{k}"] = sum(outer / observed if observed else 0.0
                                                 for outer, observed in values) / len(values)
    boundary_counts = [{"condition_id": row["condition_id"], "threshold": row["threshold"],
                        "detections": row[boundary_count_key]} for row in artificial]
    return {"step": step, "checkpoint_sha256": checkpoint_sha256,
            "countmatched_threshold": threshold, "pooled_ha100_cm200_r3": hits / eligible if eligible else 0.0,
            "trajectory_counts": counts, "edge8_fraction": fractions, "edge8_counts": edge_counts,
            "artificial_boundary_detections": boundary_counts,
            "conditional_cdf_at_1": error1 / error5 if error5 else 0.0,
            "matched_rmse": math.sqrt(squared / error5) if error5 else 0.0}

def selection_evaluation_config(inference_backend: dict[str, Any],
                                recipe_identity: dict[str, str]) -> dict[str, Any]:
    return {"protocol": STAGE2_SELECTION_PROTOCOL_ID,
                       "trajectory_protocol": STAGE2_TRAJECTORY_PROTOCOL_ID,
                       "edge_protocol": STAGE2_EDGE_PROTOCOL_ID,
                       "artificial_boundary_protocol": STAGE2_ARTIFICIAL_PROTOCOL_ID,
                       "ha_observations": 100, "ha_microbatch": 16, "ha_margin": 3,
                       "countmatched_target": 200, "edge_nms_size": 8,
                       "edge_top_k": [1000, 2000], "artificial_thresholds": list(ARTIFICIAL_THRESHOLDS),
                       "trajectory_image_count": 256, "warp_support_before_nms": True,
                       "boundary_count": "artifact-region detections",
                       "inference_backend": inference_backend,
                       "recipe": recipe_identity}


def load_candidate(path, digest, step, *, device="cpu", formal=True):
    """Load a verified full Stage 2 checkpoint without executing pickle code."""
    from ..weights import _construct_model
    from .checkpoint import load_full_checkpoint
    payload, _ = load_full_checkpoint(path, expected_sha256=digest, expected={
        "stage": "stage2_magicpoint", "model_type": "magicpoint", "update": step,
        "checkpoint_kind": "full_training_checkpoint", "checkpoint_id": f"update-{step:08d}"})
    if formal and not (payload.get("mode") == "formal" or payload.get("formal_recipe") is True):
        raise Stage2EvaluationError("formal selection requires formal Stage 2 checkpoints")
    state = payload["model_state"]
    model = _construct_model(state, "magicpoint").to_empty(device="cpu")
    model.load_state_dict(state, strict=True)
    if not all(bool(torch.isfinite(t).all()) for t in model.state_dict().values()):
        raise Stage2EvaluationError("nonfinite candidate model")
    return model.to(device=device, memory_format=torch.channels_last).eval(), payload


def _verify_legacy_lineage(lineage_path, owners, specs):
    """Verify explicit private-format resume manifests across candidate owners."""
    from .selection import CANDIDATE_STEPS
    source = Path(lineage_path).resolve()
    paths = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(paths, dict) or not paths:
        raise Stage2EvaluationError("lineage must map run IDs to manifest paths")
    manifests = {}
    for run_id, name in paths.items():
        path = Path(name).expanduser()
        path = path if path.is_absolute() else source.parent / path
        if path.is_symlink() or not path.is_file():
            raise Stage2EvaluationError("unsafe lineage manifest")
        manifests[run_id] = (json.loads(path.read_text(encoding="utf-8")), sha256_file(path))
    final_ids = [run_id for run_id, (m, _) in manifests.items() if m.get("status") == "COMPLETED"]
    if len(final_ids) != 1:
        raise Stage2EvaluationError("lineage requires one completed final run")
    final_training = manifests[final_ids[0]][0].get("training", {})
    if (final_training.get("optimizer_updates") != 15000
            or final_training.get("completed_target_updates") is not True):
        raise Stage2EvaluationError("final formal run is incomplete")
    run_id, cursor, visited, assigned = final_ids[0], 15000, set(), {}
    while True:
        if run_id in visited or run_id not in manifests:
            raise Stage2EvaluationError("missing or cyclic resume ancestry")
        visited.add(run_id)
        manifest, _ = manifests[run_id]
        training = manifest.get("training", {})
        if (manifest.get("run_id") != run_id or manifest.get("formal") is not True
                or training.get("stage") != "stage2_magicpoint" or training.get("mode") != "formal"):
            raise Stage2EvaluationError("invalid formal resume manifest")
        start = training.get("start_update")
        resumed = manifest.get("resumed_from")
        if type(start) is not int or not 0 <= start <= cursor:
            raise Stage2EvaluationError("invalid resume boundary")
        for step in CANDIDATE_STEPS:
            if start < step <= cursor or (start == 0 and step <= cursor):
                row = training.get("checkpoints", {}).get(f"update-{step:08d}", {})
                if (owners[step] != run_id or row.get("sha256") != specs[step]["sha256"]
                        or row.get("update") != step):
                    raise Stage2EvaluationError("candidate is not registered to its resume owner")
                assigned[step] = run_id
        if resumed is None:
            if start != 0:
                raise Stage2EvaluationError("resume ancestry omits the initial run")
            break
        parent_id = resumed.get("run_id")
        if (resumed.get("update") != start or parent_id not in manifests
                or resumed.get("manifest_sha256") != manifests[parent_id][1]):
            raise Stage2EvaluationError("resume parent manifest digest differs")
        parent = manifests[parent_id][0]
        if parent.get("status") not in ("INCOMPLETE", "FAILED", "RUNNING"):
            raise Stage2EvaluationError("resume parent has an invalid status")
        checkpoint = parent.get("training", {}).get("checkpoints", {}).get(f"update-{start:08d}", {})
        if (resumed.get("checkpoint_id") != f"update-{start:08d}"
                or any(resumed.get(k) != checkpoint.get(k) for k in ("path", "sha256"))
                or any(parent.get(k) != manifest.get(k) for k in ("config_sha256", "source_sha256", "inputs"))):
            raise Stage2EvaluationError("resume checkpoint or training identity differs")
        run_id, cursor = parent_id, start
    if set(assigned) != set(CANDIDATE_STEPS) or visited != set(manifests):
        raise Stage2EvaluationError("lineage does not resolve the six candidates")


def _candidate_config_identity(payload):
    digest = payload.get("config_sha256")
    if payload.get("semantics_version") != "stage2_border8_full_hard_ce_no_validation_v1":
        return digest
    config = payload.get("config")
    if not isinstance(config, dict) or sha256_value(config) != digest:
        raise Stage2EvaluationError("candidate configuration digest differs")
    scientific_config = copy.deepcopy(config)
    scientific_config["data"]["sampling"].pop("workers")
    return sha256_value(scientific_config)


def candidate_specs(path, *, formal=True, lineage=None):
    from .selection import CANDIDATE_STEPS
    source = Path(path).resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {str(s) for s in CANDIDATE_STEPS}:
        raise Stage2EvaluationError("candidate map must contain exactly the six fixed steps")
    result, signature, owners = {}, None, {}
    for step in CANDIDATE_STEPS:
        row = value[str(step)]
        if not isinstance(row, dict) or set(row) != {"path", "sha256"}:
            raise Stage2EvaluationError("candidate requires path and sha256")
        target = Path(row["path"]).expanduser()
        target = target if target.is_absolute() else source.parent / target
        model, payload = load_candidate(target, row["sha256"], step, formal=formal)
        del model
        owners[step] = payload.get("run_id")
        current = (payload.get("initial_state_sha256"), payload.get("data_identity"),
                   _candidate_config_identity(payload))
        if formal and (not owners[step] or not current[0] or not current[2]):
            raise Stage2EvaluationError("formal candidate lineage is incomplete")
        if signature is None:
            signature = current
        elif signature != current:
            raise Stage2EvaluationError("candidate checkpoints do not share a training lineage")
        result[step] = {"path": str(target), "sha256": row["sha256"]}
    if len(set(owners.values())) != 1:
        if not lineage:
            raise Stage2EvaluationError("multiple run IDs require explicit --lineage manifests")
        _verify_legacy_lineage(lineage, owners, result)
    return result


def evaluate_candidates(*, candidates, locations, device="cuda", lineage=None, progress=None):
    """Run the fixed full evaluation. This may require substantial GPU time."""
    from ..coco import load_coco_stage2_cohorts
    from ..teacher_data import configure_device, backend_identity
    from .selection import CANDIDATE_STEPS, verify_metric_counts
    target = configure_device(device, formal=True)
    specs = candidate_specs(candidates, lineage=lineage)
    cohorts = load_coco_stage2_cohorts()
    inventory = _read_locked_edge_inventory(locations)
    # Resolve and verify external assets before any candidate inference.
    inventory_rows = [(group, row) for group, rows in inventory.items() for row in rows]
    for group, row in progress_iter(inventory_rows, progress, "Validating Stage 2 edge inputs", len(inventory_rows)):
        path = _resolve_edge_image(locations, group, row["image_id"])
        if sha256_file(path) != row["image_sha256"]:
            raise Stage2EvaluationError(f"edge image hash mismatch: {group}/{row['image_id']}")
    source_rows = (*cohorts.validation, *cohorts.trajectory)
    for row in progress_iter(source_rows, progress, "Validating Stage 2 COCO inputs", len(source_rows)):
        path = locations.image_root / row["relative_path"]
        if path.is_symlink() or sha256_file(path) != row["image_sha256"]:
            raise Stage2EvaluationError(f"COCO image hash mismatch: {row['image_id']}")
    candidate_rows, evidence = [], {}
    for step in progress_iter(CANDIDATE_STEPS, progress, "Evaluating Stage 2 checkpoints", len(CANDIDATE_STEPS)):
        spec = specs[step]
        model, _ = load_candidate(spec["path"], spec["sha256"], step, device=target)
        scores = []
        for row in progress_iter(cohorts.validation, progress, f"Stage 2 validation checkpoint {step}", len(cohorts.validation)):
            clean, warped, _, support = _trajectory_input(locations, row, device=target)
            transforms, seed, digest = sample_ha_sequence(row["image_id"])
            if seed != int(row["ha_seed"]) or digest != row["homography_sequence_sha256"]:
                raise Stage2EvaluationError("frozen validation HA sequence mismatch")
            for view, mask in ((clean, None), (warped, support)):
                _, values, _ = _score_candidates(model, view, transforms, support=mask)
                scores.append(values)
        threshold = countmatched_threshold(scores, 200)
        trajectory = _trajectory_rows(model, locations, cohorts.trajectory,
                                      threshold["threshold_probability"], progress=progress)
        edge = _edge_rows(model, locations, inventory, progress=progress)
        artificial = _artificial_rows(model, progress=progress)
        row = {"step": step, "checkpoint_sha256": spec["sha256"], "countmatched_threshold": threshold,
               "protocols": {"trajectory": STAGE2_TRAJECTORY_PROTOCOL_ID, "edge": STAGE2_EDGE_PROTOCOL_ID,
                             "artificial_boundary": STAGE2_ARTIFICIAL_PROTOCOL_ID},
               "trajectory_rows": trajectory, "edge_rows": edge, "artificial_boundary_rows": artificial}
        row["evidence_sha256"] = canonical_sha256(row)
        evidence[str(step)] = row
        candidate_rows.append(_candidate_summary(step, spec["sha256"], threshold, trajectory, edge, artificial))
        del model
    metrics = {"schema_version": 1, "status": "COMPLETED", "scope": "formal",
               "inference_backend": backend_identity(target), "candidates": candidate_rows,
               "coco_fixed_manifest_sha256": cohorts.manifest_sha256, "per_image_evidence": evidence,
               "per_image_evidence_sha256": canonical_sha256(evidence)}
    verify_metric_counts(metrics, require_per_image=True, expected_trajectory=cohorts.trajectory,
                         expected_edge=inventory)
    metrics["metrics_sha256"] = canonical_sha256(metrics)
    return metrics


# Canonical ordered image IDs and hashes from the locked Phase 9C inventory.
EDGE_INVENTORY_IDENTITY_SHA256 = "70a10f2e0ffa1ef69d899d6890184bd2f854865b9f971908c18782d63c54291c"


def _inventory_from_evidence(metrics):
    """Recover the fixed inventory identity from sealed per-image evidence."""
    evidence = metrics.get("per_image_evidence", {})
    if not evidence:
        raise Stage2EvaluationError("saved metrics lack per-image evidence")
    rows = next(iter(evidence.values())).get("edge_rows", [])
    inventory = {group: [] for group in REQUIRED_EDGE_COHORTS}
    for row in rows:
        group = row.get("group")
        if group not in inventory:
            raise Stage2EvaluationError("unknown edge cohort")
        inventory[group].append({"image_id": row["image_id"], "image_sha256": row["image_sha256"]})
    if sha256_value(inventory) != EDGE_INVENTORY_IDENTITY_SHA256:
        raise Stage2EvaluationError("saved edge inventory identity differs from the fixed cohort")
    return inventory


def select_and_export(*, metrics_path, candidates, output, inventory_root=None, aggregate_only=False, lineage=None):
    from ..coco import load_coco_stage2_cohorts
    from ..weights import save_weights
    from ..teacher_data import _json_new
    from .selection import select_checkpoint, verify_metric_counts
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    digest = metrics.get("metrics_sha256")
    if digest is not None and digest != canonical_sha256({k: v for k, v in metrics.items() if k != "metrics_sha256"}):
        raise Stage2EvaluationError("metrics digest mismatch")
    specs = candidate_specs(candidates, formal=not aggregate_only, lineage=lineage)
    expected = None
    if not aggregate_only:
        backend = metrics.get("inference_backend", {})
        cuda_backend = (backend.get("device_type") == "cuda" or backend.get("execution_scope") == "formal")
        if (not digest or metrics.get("status") != "COMPLETED" or not cuda_backend
                or metrics.get("coco_fixed_manifest_sha256") != load_coco_stage2_cohorts().manifest_sha256):
            raise Stage2EvaluationError("formal selection requires sealed metrics and the locked inventory")
        cohorts = load_coco_stage2_cohorts()
        inventory = (_read_locked_edge_inventory(Stage2Locations(".", inventory_root)) if inventory_root
                     else _inventory_from_evidence(metrics))
        expected = (cohorts.trajectory, inventory)
    verify_metric_counts(metrics, require_per_image=not aggregate_only,
                         expected_trajectory=expected[0] if expected else None,
                         expected_edge=expected[1] if expected else None)
    decision = select_checkpoint(metrics)
    for row in metrics["candidates"]:
        if row.get("checkpoint_sha256") != specs[row["step"]]["sha256"]:
            raise Stage2EvaluationError("metric checkpoint identity differs from candidate")
    step = decision["winner_step"]
    spec = specs[step]
    model, _ = load_candidate(spec["path"], spec["sha256"], step, formal=not aggregate_only)
    out = Path(output).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    save_weights(model, out / "magicpoint.pth")
    decision.update(scope="aggregate_only" if aggregate_only else "formal",
                    metrics_sha256=sha256_file(metrics_path), checkpoint_sha256=spec["sha256"],
                    weights_sha256=sha256_file(out / "magicpoint.pth"))
    _json_new(out / "selection.json", decision)
    return decision
