"""Portable Stage 3 teacher calibration and resumable full-image export."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import multiprocessing
from pathlib import Path
import json
import tempfile

import numpy as np
import torch

from ..coco import read_coco_grayscale
from ..model import MagicPoint
from ..source_compatibility import compatible_source_hashes
from ..storage import package_source_hash, sha256_file, sha256_value
from ..teacher_data import _json_new, configure_device
from ..weights import load_weights
from ..cli_progress import progress_iter
from .stage3_data import discover_images, load_coco_stage3_cohorts, verify_coco_stage3_dataset
from .stage3_geometry import render_stage3_pair
from .stage3_recipe import resolve_stage3_recipe
from .stage3_teacher import (
    FullImageTeacherWriter, Stage3TeacherError, GENERATION_CANDIDATE_FLOOR,
    GENERATION_TARGET, RETAIN_REFERENCE_TARGET_FREEZE, RETAIN_COMPARISON_REFERENCE_FREEZE,
    TEACHER_PROTOCOL_ID, TILE_BATCH_SIZE, calibrate_generation_threshold,
    calibrate_retain_threshold, export_full_image_teacher, merge_tile_keypoints,
    sample_tile_homographies, tile_origins,
)

class _AutocastTeacher(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(image)


def _prepare_teacher(model, device, compile_model=True):
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch._dynamo.config.recompile_limit = 64
        model = model.to(device=device, memory_format=torch.channels_last).eval()
        return torch.compile(_AutocastTeacher(model).eval(), mode="default", dynamic=False) if compile_model else model
    return model.to(device).eval()


def _source_hash():
    return package_source_hash(("cli_progress.py", "training/stage3_pipeline.py", "training/stage3_teacher.py",
        "training/stage3_geometry.py", "training/stage3_loss.py", "training/stage3_data.py",
        "training/stage3_pilot.py", "training/stage3_recipe.py", "evaluation.py",
        "_teacher_nms.py", "geometry.py", "model.py", "coco.py"))


def _compatible_source_hashes():
    return compatible_source_hashes("stage3_pipeline", _source_hash())


def _decode_teacher_input(root, row):
    path = Path(root) / Path(row.get("relative_path", row["image_id"] + ".jpg")).name
    if path.is_symlink() or sha256_file(path) != row["image_sha256"]:
        raise Stage3TeacherError(f"source image identity changed: {row['image_id']}")
    image = read_coco_grayscale(path)
    if tuple(image.shape[-2:]) != (int(row["source_height"]), int(row["source_width"])):
        raise Stage3TeacherError(f"source dimensions changed: {row['image_id']}")
    return image


def _init_homography_worker():
    torch.set_num_threads(1)


@torch.inference_mode()
def _sample_teacher_group(seed, image_id, origins, adaptation):
    return torch.stack([sample_tile_homographies(seed, image_id, y, x, adaptation=adaptation)
                        for y, x in origins]).numpy()


@contextmanager
def _prefetch_teacher_inputs(rows, image_root, *, seed, adaptation, device):
    """Four decoders and four spawn workers, with at most four images pending."""
    decoders = ThreadPoolExecutor(max_workers=4, thread_name_prefix="teacher-decode")
    samplers = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_homography_worker)
    pending, rows = deque(), iter(rows)

    def submit(row):
        origins = tile_origins(int(row["source_height"]), int(row["source_width"]))
        decode = decoders.submit(_decode_teacher_input, image_root, row)
        groups = [samplers.submit(_sample_teacher_group, seed, row["image_id"],
                                  origins[i:i + TILE_BATCH_SIZE], adaptation)
                  for i in range(0, len(origins), TILE_BATCH_SIZE)]
        pending.append((row["image_id"], decode, groups))

    def ordered():
        for _ in range(4):
            row = next(rows, None)
            if row is not None:
                submit(row)
        while pending:
            image_id, decode, groups = pending.popleft()
            image = decode.result()
            transforms = torch.cat([torch.from_numpy(f.result()) for f in groups], dim=0)
            if device.type == "cuda":
                image, transforms = image.pin_memory(), transforms.pin_memory()
            row = next(rows, None)
            if row is not None:
                submit(row)
            yield image_id, image, transforms

    try:
        yield ordered()
    finally:
        decoders.shutdown(wait=True, cancel_futures=True)
        samplers.shutdown(wait=True, cancel_futures=True)


def verified_stage2(run):
    """Recheck the saved selection against all six registered candidates and metrics."""
    from .run_selection import discover_candidates
    from .stage2_evaluation import select_and_export
    run = Path(run).expanduser().resolve()
    selected = run / "selected"
    receipt = json.loads((selected / "selection.json").read_text())
    if receipt.get("scope") != "formal":
        raise ValueError("formal Stage 3 requires a formal Stage 2 selection")
    with discover_candidates(run) as (candidates, lineage), tempfile.TemporaryDirectory() as tmp:
        result = select_and_export(metrics_path=run / "candidate_metrics.json", candidates=candidates,
                                   output=Path(tmp) / "selected", lineage=lineage)
        if any(result.get(k) != receipt.get(k) for k in
               ("winner_step", "scope", "metrics_sha256", "checkpoint_sha256")):
            raise ValueError("Stage 2 selection receipt differs from verified candidates")
        exported = load_weights(Path(tmp) / "selected/magicpoint.pth", expected_model_type="magicpoint")
        saved = load_weights(selected / "magicpoint.pth", expected_model_type="magicpoint")
        if (sha256_file(selected / "magicpoint.pth") != receipt.get("weights_sha256") or
                any(not torch.equal(v, saved.state_dict()[k]) for k, v in exported.state_dict().items())):
            raise ValueError("selected Stage 2 weights differ from the winning checkpoint")
    return saved, receipt["checkpoint_sha256"], sha256_file(selected / "selection.json")


def _parent(weights, stage2_run, formal):
    if formal:
        if not stage2_run:
            raise ValueError("formal Stage 3 requires --stage2-run")
        model, digest, selection = verified_stage2(stage2_run)
        if weights and sha256_file(weights) != sha256_file(Path(stage2_run) / "selected/magicpoint.pth"):
            raise ValueError("formal teacher must use the selected Stage 2 weights")
        return model, digest, selection
    if not weights:
        raise ValueError("custom Stage 3 requires --weights")
    return load_weights(weights, expected_model_type="magicpoint"), sha256_file(weights), None


def _rows(image_root, formal, fixed_cohorts=False, progress=None):
    if formal or fixed_cohorts:
        cohorts = load_coco_stage3_cohorts()
        if formal:
            verify_coco_stage3_dataset(image_root, cohorts, progress=progress)
        return [dict(r, source_height=int(r["source_height"]), source_width=int(r["source_width"]))
                for r in cohorts.all_rows], cohorts
    return discover_images(image_root, progress=progress), None


def _export(model, image, image_id, config, threshold, transforms=None):
    teacher = config["teacher"]
    return export_full_image_teacher(model, image, image_id, seed=config["seed"],
        generation_threshold=threshold, adaptation=teacher["adaptation"],
        channels_last=True, precomputed_transforms=transforms)


def _receipt(value):
    return dict(value, sha256=sha256_value(value))


def _read_receipt(path, schema):
    value = json.loads(Path(path).read_text())
    if (value.get("schema") != schema or value.get("status") != "COMPLETED" or
            value.get("sha256") != sha256_value({k: v for k, v in value.items() if k != "sha256"})):
        raise ValueError(f"invalid receipt: {path}")
    return value


def _calibration_inputs(image_root, rows, ids, model, config, cohorts=None, progress=None):
    lookup = {r["image_id"]: r for r in rows}
    result = []
    reference = None
    for image_id in progress_iter(ids, progress, "Stage 3 calibration teacher inference", len(ids)):
        row = lookup.get(image_id)
        if row is None:
            # The fixed generation cohort contains four images ineligible for training.
            if reference is None:
                reference = cohorts.pilot_image_rows() if cohorts else load_coco_stage3_cohorts().pilot_image_rows()
            row = reference[image_id]
        image = _decode_teacher_input(image_root, row).to(next(model.parameters()).device)
        exported = _export(model, image, image_id, config, GENERATION_CANDIDATE_FLOOR)
        result.append(dict(exported, origins=exported["tile_origins_yx"],
                           tile_hw=tuple(config["teacher"]["tile_hw"])))
    return result


def _retain_views(image_root, rows, caches, ids, threshold, seed, offset, progress=None, label="Stage 3 retain calibration"):
    lookup = {r["image_id"]: r for r in rows}
    cached = {r["image_id"]: r for r in caches}
    views = []
    for order, image_id in enumerate(progress_iter(ids, progress, label, len(ids))):
        row = lookup.get(image_id)
        if row is None:
            row = load_coco_stage3_cohorts().pilot_image_rows()[image_id]
        image = _decode_teacher_input(image_root, row)
        export = cached[image_id]
        points, scores, _ = merge_tile_keypoints(export["candidates"], export["origins"],
            export["source_hw"], nms=4, threshold=threshold, top_k=0, tile_hw=export["tile_hw"])
        rendered = render_stage3_pair(image, torch.from_numpy(points), torch.from_numpy(scores),
            seed=seed, draw=offset + order, retain_threshold=0.0, photo_config={"enable": False},
            coverage=torch.ones(tuple(image.shape[-2:]), dtype=torch.uint8))
        for i, name in enumerate(("view0", "view1")):
            views.append(dict(image_id=image_id, view=name,
                points=rendered["retain_candidate_points"][i].numpy(),
                scores=rendered["retain_candidate_scores"].numpy(),
                geometry_valid=rendered["retain_candidate_geometry_valid"][i].numpy(),
                valid=rendered[("valid_mask", "warped_valid_mask")[i]][0].numpy()))
    return views


def _formal_cohorts(cohorts):
    ref = cohorts.reference
    return (list(ref["calibration_ids"]), list(ref["comparison_ids"]),
            list(ref["calibration_retain_view_ids"]), list(ref["comparison_retain_view_ids"]))


def calibrate_stage3(*, image_root, output, weights=None, stage2_run=None, formal=False,
                     device="cpu", target_points=None, comparison_points=None,
                     target_cells=None, comparison_cells=None, fixed_cohorts=False, progress=None):
    if progress is not None:
        progress.note("Stage 3 calibration: loading source images and teacher")
    target = configure_device(device, formal=formal)
    model, parent, selection = _parent(weights, stage2_run, formal)
    rows, cohorts = _rows(image_root, formal, fixed_cohorts, progress)
    config = resolve_stage3_recipe()
    if formal or fixed_cohorts:
        if any(v is not None for v in (target_points, comparison_points, target_cells, comparison_cells)):
            raise ValueError("formal calibration targets cannot be overridden")
        cal, cmp, cal_views, cmp_views = _formal_cohorts(cohorts)
        target_points = GENERATION_TARGET
        comparison_points = cohorts.reference["generation"]["comparison_reference_points_per_image"]
        target_cells, comparison_cells = RETAIN_REFERENCE_TARGET_FREEZE, RETAIN_COMPARISON_REFERENCE_FREEZE
    else:
        if any(v is None or not 0 < float(v) < float("inf")
               for v in (target_points, target_cells)):
            raise ValueError("custom calibration requires positive --target-points and --target-cells")
        comparison_points = comparison_points if comparison_points is not None else target_points
        comparison_cells = comparison_cells if comparison_cells is not None else target_cells
        if any(not 0 < float(v) < float("inf") for v in (comparison_points, comparison_cells)):
            raise ValueError("comparison targets must be finite and positive")
        if len(rows) < 2:
            raise ValueError("calibration requires at least two images")
        mid = max(1, len(rows) * 4 // 5)
        cal, cmp = [r["image_id"] for r in rows[:mid]], [r["image_id"] for r in rows[mid:]]
        eligible = {r["image_id"] for r in rows
                    if min(136, r["source_height"] // 3, r["source_width"] // 4) >= 80}
        cal_views, cmp_views = [i for i in cal if i in eligible], [i for i in cmp if i in eligible]
        if not cal_views or not cmp_views:
            raise ValueError("both calibration splits need an Adaptive Crop eligible image")
    model = _prepare_teacher(model, target)
    if progress is not None:
        progress.note("Stage 3 calibration: measuring candidate density")
    caches = _calibration_inputs(image_root, rows, cal + cmp, model, config, cohorts, progress)
    if progress is not None:
        progress.note("Stage 3 calibration: selecting generation threshold")
    generation = calibrate_generation_threshold(caches, calibration_ids=cal, comparison_ids=cmp,
        target_mean=float(target_points), comparison_target_mean=float(comparison_points),
        expected_calibration_images=len(cal), expected_comparison_images=len(cmp),
        reference_profile_id="phase10b1_reference_v1" if formal else "custom")
    threshold = generation["threshold"]
    a = _retain_views(image_root, rows, caches, cal_views, threshold, config["seed"], 100_000,
                      progress, "Stage 3 retain calibration views")
    b = _retain_views(image_root, rows, caches, cmp_views, threshold, config["seed"], 0,
                      progress, "Stage 3 retain comparison views")
    if progress is not None:
        progress.note("Stage 3 calibration: selecting retain threshold and checking comparison views")
    retain = calibrate_retain_threshold(a, calibration_ids=cal, comparison_ids=cmp,
        calibration_view_ids=cal_views, comparison_view_ids=cmp_views,
        target_mean=float(target_cells), comparison_target_mean=float(comparison_cells),
        comparison_views=b, expected_calibration_images=len(cal), expected_comparison_images=len(cmp),
        expected_calibration_eligible_images=len(cal_views), expected_comparison_eligible_images=len(cmp_views),
        reference_profile_id="phase10b1_reference8_v1" if formal else "custom")
    if (formal or fixed_cohorts) and (not generation["comparison_within_10pct"] or
            not retain["comparison_views"]["within_10pct"] or
            not retain["comparison_views"]["empty_view_rate_at_most_1pct"]):
        raise ValueError("fixed-cohort calibration comparison failed its quality guards")
    common = dict(parent_checkpoint_sha256=parent, selection_sha256=selection,
                  source_sha256=_source_hash(), recipe_sha256=sha256_value(config),
                  profile="formal" if formal else "custom",
                  cohort_manifest_sha256=cohorts.manifest_sha256 if cohorts else sha256_value(rows))
    generation, retain = _receipt(dict(generation, **common)), _receipt(dict(retain, **common))
    if progress is not None:
        progress.note(f"Writing Stage 3 calibration receipts | Output: {output}")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    _json_new(out / "generation.json", generation)
    _json_new(out / "retain.json", retain)
    return {"status": "COMPLETED", "generation_threshold": threshold,
            "retain_threshold": retain["threshold"], "profile": common["profile"]}


def _calibration_receipts(directory, parent, selection, formal):
    directory = Path(directory)
    generation = _read_receipt(directory / "generation.json", "stage3_generation_calibration_v1")
    retain = _read_receipt(directory / "retain.json", "stage3_retain_calibration_v1")
    allowed_sources = _compatible_source_hashes()
    if generation.get("source_sha256") != retain.get("source_sha256"):
        raise ValueError("calibration receipts have different source fingerprints")
    for receipt in (generation, retain):
        if (receipt.get("parent_checkpoint_sha256") != parent or receipt.get("selection_sha256") != selection
                or receipt.get("source_sha256") not in allowed_sources
                or receipt.get("recipe_sha256") != sha256_value(resolve_stage3_recipe())
                or receipt.get("profile") != ("formal" if formal else "custom")):
            raise ValueError("calibration parent, source, recipe or profile differs")
    return generation, retain


def generate_stage3(*, image_root, output, weights=None, stage2_run=None, formal=False,
                    device="cpu", calibration=None, pilot=None, threshold=None,
                    retain_threshold=None, resume=False, fixed_cohorts=False, progress=None):
    if progress is not None:
        progress.note("Stage 3 teacher generation: validating calibration and input cohort")
    target = configure_device(device, formal=formal)
    model, parent, selection = _parent(weights, stage2_run, formal)
    rows, cohorts = _rows(image_root, formal, fixed_cohorts, progress)
    config = resolve_stage3_recipe()
    if calibration:
        if threshold is not None or retain_threshold is not None:
            raise ValueError("choose calibration or explicit thresholds")
        generation, retain = _calibration_receipts(calibration, parent, selection, formal)
        threshold, retain_threshold = generation["threshold"], retain["threshold"]
        gen_sha, retain_sha = generation["sha256"], retain["sha256"]
        expected_cohort = cohorts.manifest_sha256 if cohorts else sha256_value(rows)
        if generation["cohort_manifest_sha256"] != expected_cohort or retain["cohort_manifest_sha256"] != expected_cohort:
            raise ValueError("calibration image cohort differs")
    else:
        if formal or threshold is None or retain_threshold is None:
            raise ValueError("use calibration or provide both generation and retain thresholds")
        gen_sha = sha256_value({"explicit_generation_threshold": float(threshold)})
        retain_sha = sha256_value({"explicit_retain_threshold": float(retain_threshold)})
    if formal:
        if not pilot:
            raise ValueError("formal generation requires verified --pilot evidence")
        from .stage3_pilot import verify_pilot
        result = verify_pilot(pilot, calibration=calibration, image_root=image_root,
                              stage2_run=stage2_run, progress=progress)
        pilot_sha = result["sha256"]
    else:
        if pilot:
            raise ValueError("pilot evidence is only used for formal generation")
        pilot_sha = sha256_value({"profile": "custom", "parent": parent})
    if not 0 < float(threshold) < 1 or not 0 < float(retain_threshold) < 1:
        raise ValueError("thresholds must lie in (0,1)")
    image_rows = [{k: row[k] for k in ("image_id", "image_sha256", "source_height", "source_width")}
                  for row in rows]
    with FullImageTeacherWriter(output, image_rows=image_rows, parent_checkpoint_sha256=parent,
            generation_threshold=threshold, generation_receipt_sha256=gen_sha,
            retain_receipt_sha256=retain_sha, pilot_gate_receipt_sha256=pilot_sha,
            source_sha256=_source_hash(), config_sha256=sha256_value(config), seed=config["seed"],
            resume=resume, retain_threshold=retain_threshold, profile="formal" if formal else "custom",
            progress=progress) as writer:
        if writer.already_complete:
            manifest = writer.complete()
        else:
            model = _prepare_teacher(model, target)
            start = len(writer.records)
            remaining = rows[start:]
            if target.type == "cuda":
                with _prefetch_teacher_inputs(remaining, image_root, seed=config["seed"],
                        adaptation=config["teacher"]["adaptation"], device=target) as inputs:
                    for image_id, image, transforms in progress_iter(
                            inputs, progress, "Stage 3 teacher generation", len(remaining)):
                        exported = _export(model, image.to(target, non_blocking=True), image_id,
                                           config, threshold, transforms)
                        exported["image_sha256"] = writer.by_id[image_id]["image_sha256"]
                        writer.add(exported)
            else:
                for row in progress_iter(remaining, progress, "Stage 3 teacher generation", len(remaining)):
                    image = _decode_teacher_input(image_root, row).to(target)
                    exported = _export(model, image, row["image_id"], config, threshold)
                    exported["image_sha256"] = row["image_sha256"]
                    writer.add(exported)
            if progress is not None:
                progress.note(f"Validating and publishing Stage 3 teachers | Output: {output}")
            manifest = writer.complete()
    return {"status": manifest["status"], "images": len(manifest["images"]),
            "profile": manifest["profile"], "output": str(output)}


def verify_formal_inputs(stage2_run, evidence, *, teachers, image_root, progress=None):
    evidence = Path(evidence)
    manifest = json.loads((Path(teachers) / "manifest.json").read_text())
    if manifest.get("profile") != "formal":
        raise ValueError("formal training requires formal teachers")
    _, parent, selection = _parent(None, stage2_run, True)
    generation, retain = _calibration_receipts(evidence / "calibration", parent, selection, True)
    from .stage3_pilot import verify_pilot
    pilot = verify_pilot(evidence / "pilot", calibration=evidence / "calibration",
                         image_root=image_root, stage2_run=stage2_run, progress=progress)
    if (manifest["parent_checkpoint_sha256"] != parent or
            manifest["generation_calibration_receipt_sha256"] != generation["sha256"] or
            manifest["retain_calibration_receipt_sha256"] != retain["sha256"] or
            manifest["pilot_gate_receipt_sha256"] != pilot["sha256"] or
            manifest["retain_threshold"] != retain["threshold"]):
        raise ValueError("formal teacher lineage differs")
    return pilot
