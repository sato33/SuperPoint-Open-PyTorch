#!/usr/bin/env python3
"""Measure SuperPoint forward, extraction, matching and CUDA memory."""
import argparse
import json
import sys
import time

from superpoint_open.evaluation_cli import evaluation_device
from superpoint_open.evaluation_paths import EvaluationPaths
from superpoint_open.evaluation_runtime import run_performance_evaluation
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--match-image")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--output", required=True, help="new JSON file")
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), required=True)
    parser.add_argument("--dtype", choices=("float32", "float16"), required=True)
    parser.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--nms-size", type=int, help="single-image NMS size (default 8, formal 4)")
    parser.add_argument("--matching-nms-size", type=int, help="paired NMS size (default single-image size, formal 8)")
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--formal", action="store_true", help="require frozen inputs and RTX 4090 settings")
    output_format = parser.add_mutually_exclusive_group()
    output_format.add_argument("--json", action="store_true", help="print the saved measurement JSON")
    output_format.add_argument("--print-manifest", action="store_true",
                               help="print the saved manifest, measurements and verification as JSON")
    args = parser.parse_args()
    progress = Progress()
    progress.note(f"Starting performance evaluation\nOutput: {args.output}")
    nms_size = args.nms_size if args.nms_size is not None else (4 if args.formal else 8)
    matching_nms_size = args.matching_nms_size if args.matching_nms_size is not None else (8 if args.formal else nms_size)
    started = time.monotonic()
    try:
        paths = EvaluationPaths(args.workspace)
        result = run_performance_evaluation(paths,
            checkpoint_path=args.checkpoint, image_path=args.image, match_image_path=args.match_image,
            output_path=args.output, device_name=evaluation_device(args.device), dtype_name=args.dtype,
            image_hw=args.size, warmup=args.warmup, repeats=args.repeats,
            nms_size=nms_size, matching_nms_size=matching_nms_size, top_k=args.top_k, threshold=args.threshold,
            compile_model=args.compile, formal=args.formal, progress=progress)
        if args.print_manifest:
            manifest = paths.artifact_path(result["manifest_path"])
            result["manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
    except (ValueError, RuntimeError, OSError) as error:
        progress.note(f"Performance evaluation failed: {error}")
        print(json.dumps({"status": "ERROR", "message": str(error)}), file=sys.stderr)
        return 2
    progress.note(f"Performance evaluation completed; output: {args.output}")
    if args.print_manifest or args.json:
        print(json.dumps(result if args.print_manifest else result["report"],
                         ensure_ascii=False, indent=2, allow_nan=False))
    else:
        report = result["report"]
        concise = {f"{key}_mean_ms": value["mean_ms"] for key, value in report.get("measurements", {}).items()
                   if value is not None and key in ("model_forward", "nms", "sparse_descriptor_sampling",
                                                    "feature_extraction", "matching", "matching_inclusive_pair")}
        concise["gpu_memory"] = report.get("memory")
        concise["device"] = report.get("device")
        print(json.dumps({"status": result.get("status"), "metrics": concise,
                          "elapsed_seconds": time.monotonic() - started,
                          "result_file": str(paths.artifact_path(result["artifact_path"]))},
                         ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
