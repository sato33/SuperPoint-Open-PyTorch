#!/usr/bin/env python3
"""Compute paired intervals from two completed evaluation runs."""
import argparse
import json
import sys

from superpoint_open.evaluation_paths import EvaluationPaths
from superpoint_open.evaluation_runners import _write_json_exclusive, compare_evaluation_runs
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("hpatches", "megadepth1500", "scannet1500"), required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", required=True)
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--runs-root", help="directory containing domain/run-id")
    parser.add_argument("--output", required=True, help="new JSON file")
    args = parser.parse_args()
    progress = Progress()
    progress.note(f"Starting paired {args.domain} evaluation comparison")
    try:
        paths = EvaluationPaths(args.workspace, output=args.runs_root)
        target = paths.artifact_path(args.output)
        result = compare_evaluation_runs(paths, domain=args.domain, baseline_id=args.baseline_run,
                                         candidate_id=args.candidate_run, progress=progress)
        digest = _write_json_exclusive(target, result)
        progress.note(f"Paired evaluation comparison completed; output: {target}")
        print(json.dumps({"status": "COMPLETED", "sha256": digest}))
    except (ValueError, OSError, RuntimeError) as error:
        progress.note(f"Paired evaluation comparison failed: {error}")
        print(json.dumps({"status": "ERROR", "message": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
