#!/usr/bin/env python3
"""Calibrate or generate resumable HA100 MagicPoint teachers."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from superpoint_open.cli_progress import Progress

from superpoint_open.teacher_data import calibrate_teachers, generate_teachers



def _check_stage3_output(output):
    """Check the Stage 3 writer's platform and destination before model work."""
    if sys.platform != "linux":
        raise ValueError("Stage 3 teacher generation requires Linux file locking and renameat2")
    from superpoint_open.download import DownloadError, _promote_noreplace

    destination = Path(output).absolute()
    if any(path.is_symlink() for path in (destination, *destination.parents)):
        raise ValueError("Stage 3 teacher destination cannot contain a symlink")
    # A not-yet-created parent will be on its nearest existing ancestor's filesystem.
    parent = next(path for path in destination.parents if path.exists())
    try:
        with TemporaryDirectory(prefix=".stage3-preflight-", dir=parent) as directory:
            source = Path(directory) / "source"
            source.mkdir()
            _promote_noreplace(source, Path(directory) / "promoted")
    except (OSError, DownloadError) as error:
        raise ValueError(f"Stage 3 teacher output requires working atomic no-replace directory promotion: {error}") from error

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "generate", "pilot"), required=True)
    parser.add_argument("--stage", type=int, choices=(2, 3), default=2)
    parser.add_argument("--stage2-run", help="Stage 2 run with selected/ output for formal Stage 3")
    parser.add_argument("--fixed-coco-cohorts", action="store_true",
                        help="Use the bundled Stage 3 COCO calibration and generation image lists without formal selection receipts")
    parser.add_argument("--pilot", help="Stage 3 pilot evidence directory")
    parser.add_argument("--retain-threshold", type=float)
    parser.add_argument("--target-points", type=float)
    parser.add_argument("--comparison-points", type=float)
    parser.add_argument("--target-cells", type=float)
    parser.add_argument("--comparison-cells", type=float)
    parser.add_argument("--image-root", required=True, help="COCO train2014 or custom image directory")
    parser.add_argument("--weights", help="Compatible MagicPoint .pth")
    parser.add_argument("--output", required=True, help="Calibration JSON or new teacher directory")
    parser.add_argument("--cohort", choices=("custom", "formal"), default="custom")
    parser.add_argument("--parent-checkpoint", help="Formal Stage 1 terminal .pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--target-points-per-view", type=float)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--calibration")
    group.add_argument("--threshold", type=float)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    progress = Progress()
    common = dict(image_root=args.image_root, weights=args.weights, output=args.output,
                  cohort=args.cohort, device=args.device, deterministic=args.deterministic,
                  parent_checkpoint=args.parent_checkpoint)
    if args.stage == 3:
        if args.mode == "generate":
            try:
                _check_stage3_output(args.output)
            except ValueError as error:
                parser.error(str(error))
        from superpoint_open.training.stage3_pipeline import calibrate_stage3, generate_stage3
        formal = args.cohort == "formal"
        if args.parent_checkpoint or args.deterministic or args.target_points_per_view is not None:
            parser.error("Stage 2 options are not supported for Stage 3")
        if args.fixed_coco_cohorts and formal:
            parser.error("--fixed-coco-cohorts is for normal Stage 3 training, not formal reproduction")
        if args.mode == "pilot":
            from superpoint_open.training.stage3_pilot import run_pilot
            if not formal or not args.calibration or not args.stage2_run:
                parser.error("formal pilot requires --calibration and --stage2-run")
            if any(v is not None for v in (args.weights, args.threshold, args.retain_threshold,
                    args.target_points, args.comparison_points, args.target_cells, args.comparison_cells)) or args.resume or args.pilot:
                parser.error("formal pilot uses the selected Stage 2 weights and calibration")

            progress.note(f"Starting Stage 3 pilot evidence generation\nOutput: {args.output}")
            result = run_pilot(output=args.output, image_root=args.image_root,
                stage2_run=args.stage2_run, calibration=args.calibration, device=args.device, progress=progress)
        elif args.mode == "calibrate":
            if args.calibration or args.threshold is not None or args.retain_threshold is not None or args.resume or args.pilot:
                parser.error("generation options cannot be used for calibration")
            progress.note(f"Starting Stage 3 calibration\nOutput: {args.output}")
            result = calibrate_stage3(image_root=args.image_root, output=args.output, weights=args.weights,
                stage2_run=args.stage2_run, formal=formal, device=args.device, target_points=args.target_points,
                comparison_points=args.comparison_points, target_cells=args.target_cells,
                comparison_cells=args.comparison_cells, fixed_cohorts=args.fixed_coco_cohorts, progress=progress)
        else:
            if any(v is not None for v in (args.target_points, args.comparison_points, args.target_cells, args.comparison_cells)):
                parser.error("calibration targets cannot be used for generation")
            progress.note(f"Starting Stage 3 teacher generation\nOutput: {args.output}")
            result = generate_stage3(image_root=args.image_root, output=args.output, weights=args.weights,
                stage2_run=args.stage2_run, formal=formal, device=args.device, calibration=args.calibration,
                pilot=args.pilot, threshold=args.threshold, retain_threshold=args.retain_threshold, resume=args.resume,
                fixed_cohorts=args.fixed_coco_cohorts, progress=progress)
        status = result.get("status", "COMPLETED")
        progress.note(f"Stage 3 {args.mode}: {status} | Output: {args.output}")
        print(json.dumps(result, indent=2))
        if result.get("status") == "FAILED":
            raise SystemExit(1)
        return
    if (not args.weights or args.mode == "pilot" or args.stage2_run or args.pilot or
            any(v is not None for v in (args.retain_threshold, args.target_points, args.comparison_points,
                                         args.target_cells, args.comparison_cells))):
        parser.error("Stage 2 requires --weights and supports calibrate or generate")
    if args.mode == "calibrate":
        if args.calibration or args.threshold is not None or args.resume:
            parser.error("generation options cannot be used for calibration")
        progress.note(f"Starting Stage 2 teacher calibration\nOutput: {args.output}")
        result = calibrate_teachers(**common, target_points_per_view=args.target_points_per_view, progress=progress)
        progress.note(f"Stage 2 calibration completed | Output: {args.output}")
        print(json.dumps(result["calibration"], indent=2))
    else:
        if args.target_points_per_view is not None or (args.calibration is None and args.threshold is None):
            parser.error("generation requires --calibration or --threshold")
        progress.note(f"Starting Stage 2 teacher generation\nOutput: {args.output}")
        result = generate_teachers(**common, calibration=args.calibration, threshold=args.threshold,
                                   resume=args.resume, progress=progress)
        progress.note(f"Stage 2 teacher generation completed: {result.get('status')} | Output: {args.output}")
        print(json.dumps({k: result[k] for k in ("status", "dataset_id", "image_count", "teacher_point_count")}, indent=2))


if __name__ == "__main__":
    main()
