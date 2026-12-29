#!/usr/bin/env python3
"""Evaluate or select Stage 2 MagicPoint checkpoints."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from superpoint_open.teacher_data import _json_new
from superpoint_open.training.run_selection import discover_candidates
from superpoint_open.training.stage2_evaluation import Stage2Locations, evaluate_candidates, select_and_export
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "select"), default="select")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="Stage 2 run directory; discovers fixed candidates")
    source.add_argument("--candidates", help="Explicit JSON mapping step to path and SHA256")
    parser.add_argument("--output", help="New metrics file or export directory (defaults inside --run)")
    parser.add_argument("--metrics", help="Saved metrics JSON (defaults to RUN/candidate_metrics.json)")
    parser.add_argument("--lineage", help="Explicit run ID to manifest path map for legacy resumed runs")
    parser.add_argument("--image-root", help="COCO train2014 directory for evaluation")
    parser.add_argument("--scannet-root")
    parser.add_argument("--megadepth-root")
    parser.add_argument("--inventory-root", help="Directory containing locked Phase 9C inventory files")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aggregate-only", action="store_true", help="Select from nonformal aggregate-only metrics")
    args = parser.parse_args()
    progress = Progress()
    run = Path(args.run).expanduser().resolve() if args.run else None
    output = Path(args.output) if args.output else (run / ("candidate_metrics.json" if args.mode == "evaluate" else "selected") if run else None)
    metrics = Path(args.metrics) if args.metrics else (run / "candidate_metrics.json" if run else None)
    if output is None:
        parser.error("--output is required with --candidates")
    if args.mode == "select" and (metrics is None or not metrics.is_file()):
        parser.error("saved metrics not found; provide --metrics or explicitly run --mode evaluate")
    progress.note(f"Preparing checkpoint {args.mode} | Output: {output}")
    context = discover_candidates(run) if run else nullcontext((args.candidates, None))
    with context as (candidates, discovered_lineage):
        lineage = args.lineage or discovered_lineage
        if args.mode == "evaluate":
            if not all((args.image_root, args.scannet_root, args.megadepth_root, args.inventory_root)):
                parser.error("evaluation requires all image and inventory roots")
            if output.exists():
                raise FileExistsError(output)
            locations = Stage2Locations(args.image_root, args.inventory_root, args.scannet_root, args.megadepth_root)
            progress.note(f"Evaluating Stage 2 MagicPoint checkpoints\nOutput: {output}")
            result = evaluate_candidates(candidates=candidates, locations=locations, device=args.device,
                                         lineage=lineage, progress=progress)
            progress.note(f"Saving checkpoint evaluation metrics | Output: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            _json_new(output, result)
            progress.note(f"Checkpoint evaluation completed; metrics: {output}")
            print(json.dumps({"status": result["status"], "candidates": len(result["candidates"])}, indent=2))
        else:
            progress.note("Checking saved metrics, selecting and exporting MagicPoint")
            result = select_and_export(metrics_path=metrics, candidates=candidates, output=output,
                                       inventory_root=args.inventory_root, aggregate_only=args.aggregate_only, lineage=lineage)
            progress.note(f"Checkpoint selection completed; output: {output}")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
