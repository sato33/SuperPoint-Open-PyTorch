#!/usr/bin/env python3
"""Evaluate Shapes GT or COCO Native/HA100 detection and boundaries."""
import argparse
import json
import sys

from superpoint_open.evaluation_cli import (add_run_arguments, add_feature_arguments, evaluation_device,
                                            evaluation_paths, print_evaluation_result)
from superpoint_open.evaluation_runners import run_detector_evaluation, run_boundary_evaluation
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("shapes", "coco", "edge", "boundary"), required=True)
    add_run_arguments(parser, dataset="coco")
    add_feature_arguments(parser)
    parser.add_argument("--split", choices=("validation", "test", "native120"), default="test")
    parser.add_argument("--fixed-cohort-subset", action="store_true")
    parser.add_argument("--condition", choices=("both", "Native", "HA100"), default="both")
    args = parser.parse_args()
    progress = Progress()
    progress.note(f"Starting detector evaluation: {args.dataset} / {args.split}")
    try:
        if args.dataset in ("edge", "boundary"):
            if args.mode != "custom" or any(v is not None for v in (args.threshold, args.nms_size, args.top_k)):
                raise ValueError("standalone boundary diagnostics require custom mode and fixed settings")
            result = run_boundary_evaluation(evaluation_paths(args, "coco"),
                checkpoint_path=args.checkpoint, run_id=args.run_id, device=evaluation_device(args.device),
                dataset=args.dataset, image_root=args.dataset_root, limit=args.limit, condition=args.condition,
                progress=progress)
        else:
            result = None
        if args.dataset == "coco":
            import cv2
            import torch
            cv2.setNumThreads(1)
            torch.set_num_threads(1)
        if result is None:
            result = run_detector_evaluation(evaluation_paths(args, args.dataset),
                checkpoint_path=args.checkpoint, run_id=args.run_id, dataset=args.dataset,
                split=args.split, mode=args.mode, device=evaluation_device(args.device), limit=args.limit,
                fixed_cohort_subset=args.fixed_cohort_subset, threshold=args.threshold,
                nms_size=args.nms_size, top_k=args.top_k, progress=progress)
        print_evaluation_result(result, paths=evaluation_paths(args, args.dataset), domain="detector",
                                print_manifest=args.print_manifest, machine_json=args.json)
    except (ValueError, RuntimeError, OSError) as error:
        progress.note(f"Detector evaluation failed: {error}")
        print(json.dumps({"status": "ERROR", "message": str(error)}), file=sys.stderr)
        return 2
    progress.note(f"Detector evaluation completed: {result.get('status', 'COMPLETED')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
