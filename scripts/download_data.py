#!/usr/bin/env python3
"""Download configured external datasets with resumable, staged extraction."""
import argparse
from pathlib import Path
import sys

from superpoint_open.config import load_data_sources
from superpoint_open.download import download_datasets
from superpoint_open.paths import DatasetPaths
from superpoint_open.cli_progress import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="all", choices=("all", "coco", "hpatches", "megadepth", "scannet"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--accept-terms", action="store_true", help="Confirm you have reviewed and accepted applicable dataset terms")
    args = parser.parse_args()
    progress = Progress()
    progress.note(f"Preparing dataset download: {args.dataset}\nData root: {args.data_root}")
    sources = load_data_sources(args.sources)
    accept = args.accept_terms
    if not accept and args.dataset in ("all", "coco") and sys.stdin.isatty():
        accept = input("Accept the COCO terms at https://cocodataset.org/dataset/termsofuse.htm? [y/N] ").strip().lower() in ("y", "yes")
    results = download_datasets(DatasetPaths(args.data_root), selected=args.dataset,
                                accept_terms=accept, config=sources, progress=progress)
    for result in results:
        print(f"{result.status}: {result.dataset}: {result.message}")
    failed = any(result.status == "FAILED" for result in results)
    progress.note(f"Dataset download processing {'failed' if failed else 'finished'}: {len(results):,} dataset(s) | Data root: {args.data_root}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
