#!/usr/bin/env python3
"""Generate or verify Synthetic Shapes and inspect external datasets."""
import argparse
import json
from pathlib import Path

from superpoint_open.config import load_data_sources
from superpoint_open.cli_progress import Progress, progress_iter
from superpoint_open.data_setup import inspect_dataset
from superpoint_open.paths import DatasetPaths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--generate-shapes", action="store_true", help="Generate the full Stage 1 dataset")
    modes.add_argument("--shapes-fixture", action="store_true", help="Generate 27 samples for testing")
    modes.add_argument("--verify-shapes", metavar="PATH")
    modes.add_argument("--inspect-datasets", action="store_true")
    modes.add_argument("--verify-coco", metavar="TRAIN2014", help="Verify the fixed COCO Stage 2 split")
    modes.add_argument("--verify-evaluation", choices=("hpatches", "megadepth", "scannet"),
                       help="Verify the selected evaluation dataset and, where available, fixed-file hashes")
    parser.add_argument("--decode", choices=("none", "sample", "all"), default="sample",
                        help="COCO decode verification level")
    parser.add_argument("--output", type=Path, default=Path("data/shapes"))
    parser.add_argument("--shapes-config", type=Path)
    parser.add_argument("--workers", type=int,
                        help="Shapes CPU worker processes (default: automatic, capped below CPU count)")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    progress = Progress()
    if args.verify_shapes:
        from superpoint_open.shapes import verify_shapes_manifest
        progress.note(f"Verifying Synthetic Shapes dataset: {args.verify_shapes}")
        manifest = verify_shapes_manifest(args.verify_shapes, progress=progress)
        result = {key: manifest[key] for key in ("dataset_id", "generation_mode", "counts")}
    elif args.verify_coco:
        from superpoint_open.coco import verify_coco_stage2_dataset
        progress.note(f"Verifying COCO Stage 2 dataset: {args.verify_coco}")
        result = verify_coco_stage2_dataset(args.verify_coco, decode=args.decode, progress=progress)
    elif args.verify_evaluation:
        from superpoint_open.data_setup import verify_evaluation_dataset
        progress.note(f"Verifying {args.verify_evaluation} evaluation dataset")
        result = verify_evaluation_dataset(DatasetPaths(args.data_root), args.verify_evaluation, progress=progress)
    elif args.inspect_datasets:
        sources = load_data_sources(args.sources)
        paths = DatasetPaths(args.data_root)
        values = list(sources.values["datasets"].items())
        progress.note(f"Inspecting datasets under {args.data_root}")
        result = [inspect_dataset(paths, name, source, progress=progress)
                  for name, source in progress_iter(values, progress, "Inspecting datasets", len(values))]
    else:
        from superpoint_open.shapes import (default_shapes_workers, generate_shapes,
                                            load_shapes_config)
        workers = args.workers if args.workers is not None else default_shapes_workers()
        if workers < 1:
            parser.error("--workers must be at least 1")
        progress.note(f"Generating Synthetic Shapes dataset\nOutput: {args.output}\nWorkers: {workers}")
        result = generate_shapes(args.output, load_shapes_config(args.shapes_config),
                                 fixture=args.shapes_fixture, progress=progress, workers=workers)
        progress.note(f"Synthetic Shapes completed: {result['counts']} | Output: {result['path']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
