#!/usr/bin/env python3
"""Evaluate HPatches Historical, Exact 3.5, or both."""
import argparse
import json
import sys

from superpoint_open.evaluation_cli import (add_run_arguments, add_feature_arguments, evaluation_device,
                                            evaluation_paths, print_evaluation_result)
from superpoint_open.evaluation_runners import run_hpatches_evaluation
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, dataset="hpatches")
    add_feature_arguments(parser)
    parser.add_argument("--profile", choices=("historical", "exact", "both"), default="historical")
    parser.add_argument("--multi-topk", action="store_true")
    args = parser.parse_args()
    progress = Progress()
    progress.note(f"Starting HPatches evaluation ({args.profile})")
    try:
        result = run_hpatches_evaluation(evaluation_paths(args, "hpatches"),
            checkpoint_path=args.checkpoint, run_id=args.run_id, mode=args.mode,
            device=evaluation_device(args.device), limit=args.limit, multi_topk=args.multi_topk,
            profile=args.profile, threshold=args.threshold, nms_size=args.nms_size, top_k=args.top_k,
            progress=progress)
        print_evaluation_result(result, paths=evaluation_paths(args, "hpatches"), domain="hpatches",
                                print_manifest=args.print_manifest, machine_json=args.json)
    except (ValueError, RuntimeError, OSError) as error:
        progress.note(f"HPatches evaluation failed: {error}")
        print(json.dumps({"status": "ERROR", "message": str(error)}), file=sys.stderr)
        return 2
    progress.note(f"HPatches evaluation completed: {result.get('status', 'COMPLETED')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
