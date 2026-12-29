#!/usr/bin/env python3
"""Export authorized ScanNet .sens scenes with the official SensReader."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

from superpoint_open.scannet_export import validate_scene
from superpoint_open.cli_progress import Progress, progress_iter


def export_scene(sens_file: Path, output_root: Path, reader_dir: Path, python2: str, *, progress=None) -> str:
    scene_id = sens_file.parent.name
    if sens_file.name != f"{scene_id}.sens" or not scene_id.startswith("scene"):
        raise ValueError(f"expected <scene>/<scene>.sens, received {sens_file}")
    destination = output_root / scene_id
    if destination.is_symlink():
        raise ValueError(f"refusing symlink destination {destination}")
    if destination.exists():
        validate_scene(destination, progress=progress)
        return "SKIPPED_VALID"
    reader = reader_dir / "reader.py"
    sensor = reader_dir / "SensorData.py"
    if (reader.is_symlink() or sensor.is_symlink() or
            not reader.is_file() or not sensor.is_file()):
        raise FileNotFoundError("official ScanNet SensReader reader.py and SensorData.py are required")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{scene_id}-", dir=output_root) as temporary:
        staged = Path(temporary) / scene_id
        if progress is not None:
            progress.note(f"Exporting ScanNet scene {scene_id} with SensReader")
        subprocess.run([python2, "-B", str(reader), "--filename", str(sens_file.resolve()),
            "--output_path", str(staged), "--export_depth_images", "--export_color_images",
            "--export_poses", "--export_intrinsics"], check=True)
        validate_scene(staged, progress=progress)
        from superpoint_open.download import _promote_noreplace
        _promote_noreplace(staged, destination)
    return "EXPORTED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sens-root", type=Path, required=True,
                        help="Authorized raw ScanNet scene root containing scene*/scene*.sens")
    parser.add_argument("--output-root", type=Path, default=Path("data/scannet"))
    parser.add_argument("--reader-dir", type=Path, required=True,
                        help="Directory containing the official SensReader reader.py and SensorData.py")
    parser.add_argument("--python2", default="python2", help="Python 2 interpreter required by the official reader")
    parser.add_argument("--scene", action="append", help="Process only this scene ID, repeatable")
    args = parser.parse_args()
    progress = Progress()
    source = args.sens_root.expanduser().resolve(strict=True)
    output = args.output_root.expanduser().absolute()
    reader_dir = args.reader_dir.expanduser().resolve(strict=True)
    if output.is_symlink():
        parser.error("output root must not be a symbolic link")
    output = output.resolve()
    progress.note(f"Discovering ScanNet scenes under {source}")
    wanted = set(args.scene or [])
    files = sorted(path for path in source.glob("scene*/scene*.sens")
                   if path.is_file() and not path.is_symlink() and not path.parent.is_symlink())
    if wanted:
        files = [path for path in files if path.parent.name in wanted]
        missing = wanted - {path.parent.name for path in files}
        if missing:
            parser.error(f"requested ScanNet scenes are missing: {', '.join(sorted(missing))}")
    if not files:
        parser.error("no authorized scene*/scene*.sens files found")
    progress.note(f"Preparing ScanNet scene export: {len(files):,} scenes\nOutput: {output}")
    for sens in progress_iter(files, progress, "Preparing ScanNet scenes", len(files)):
        result = export_scene(sens, output, reader_dir, args.python2, progress=progress)
        print(f"{result}: {sens.parent.name}")
    progress.note(f"ScanNet scene export completed: {len(files):,} scenes | Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
