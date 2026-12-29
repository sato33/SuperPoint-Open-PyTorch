"""Compare the complete tiled teacher pipeline on the locked Phase 21.P subset.

The reference source is optional at runtime for the public package. This
benchmark requires it explicitly and never writes to either source tree.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


SELECTION_SHA = "a34c9f9435229eff1d659c10054f3b7a4c840e95cedef143c04a0934cd0ba5c6"
PARENT_SHA = "bdedf73ade0c424cc4144a83ef357402e3a1c1967c9a108670f4a0b2858df526"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def worker(args):
    import numpy as np
    import torch
    import yaml
    from superpoint_open.model import MagicPoint
    from superpoint_open.training import stage3_pipeline as pipeline, stage3_teacher as teacher

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    rows = json.loads(Path(args.selection).read_text())["rows"]
    previous = json.loads(Path(args.teacher_manifest).read_text())
    recipe = yaml.safe_load(Path(args.config).read_text())
    if digest(args.selection) != SELECTION_SHA or digest(args.checkpoint) != PARENT_SHA:
        raise ValueError("Phase 21.P selection or formal parent digest differs")
    if len(rows) != 24 or len({r["image_id"] for r in rows}) != 24:
        raise ValueError("expected the fixed 24 images")
    if previous["parent_checkpoint_sha256"] != PARENT_SHA:
        raise ValueError("teacher manifest parent differs")
    threshold = float(previous["generation_threshold"])
    adaptation = recipe["teacher"]["adaptation"]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state"]
    model = MagicPoint()
    model.load_state_dict(state, strict=True)
    model = (pipeline._prepare_cuda_teacher(model, device) if hasattr(pipeline, "_prepare_cuda_teacher")
             else pipeline._prepare_teacher(model, device))
    # Warm the same batch shapes as Phase 21.P. Report warmup separately
    # from the timed pipeline. Model loading is outside both intervals.
    sizes = {32}
    for row in rows:
        for batch in (min(8, row["tile_count"]), row["tile_count"] % 8):
            if batch:
                sizes.update((batch, batch * 99 % 32))
    warm_start = time.perf_counter()
    with torch.inference_mode():
        for batch in sorted(sizes - {0}):
            sample = torch.zeros((batch, 1, 240, 320), device=device).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                model(sample)
            torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - warm_start
    simple_rows = [dict(image_id=r["image_id"], image_sha256=r["image_sha256"],
                        source_height=r["source_hw"][0], source_width=r["source_hw"][1],
                        relative_path=r["image_id"] + ".jpg") for r in rows]
    prefetch = pipeline._prefetch_teacher_inputs
    options = dict(seed=0, adaptation=adaptation)
    if "device" in inspect.signature(prefetch).parameters:
        options["device"] = device
    else:
        options["tile_batch_size"] = 8
    reports = []
    for repeat in range(args.repeats):
        destination = Path(args.work) / f"labels-{repeat}"
        torch.cuda.synchronize()
        start = time.perf_counter()
        waits = exports = writes = 0.0
        with teacher.FullImageTeacherWriter(
                destination, image_rows=simple_rows, parent_checkpoint_sha256=PARENT_SHA,
                generation_threshold=threshold,
                generation_receipt_sha256=previous["generation_calibration_receipt_sha256"],
                retain_receipt_sha256=previous["retain_calibration_receipt_sha256"],
                pilot_gate_receipt_sha256=previous["pilot_gate_receipt_sha256"],
                source_sha256=previous["source_sha256"], config_sha256=previous["config_sha256"],
                seed=0, fixture_only=True) as writer:
            with prefetch(simple_rows, Path(args.image_root), **options) as inputs:
                inputs = iter(inputs)
                for row in simple_rows:
                    mark = time.perf_counter()
                    image_id, image, transforms = next(inputs)
                    waits += time.perf_counter() - mark
                    assert image_id == row["image_id"]
                    mark = time.perf_counter()
                    image = image.to(device, non_blocking=True)
                    result = teacher.export_full_image_teacher(
                        model, image, image_id, seed=0, generation_threshold=threshold,
                        adaptation=adaptation, channels_last=True, precomputed_transforms=transforms)
                    torch.cuda.synchronize()
                    exports += time.perf_counter() - mark
                    result["image_sha256"] = row["image_sha256"]
                    mark = time.perf_counter()
                    writer.add(result)
                    writes += time.perf_counter() - mark
            mark = time.perf_counter()
            writer.complete()
            finalize = time.perf_counter() - mark
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        # Hashing for comparison is outside the timed interval.
        manifest = json.loads((destination / "manifest.json").read_text())
        labels = {r["image_id"]: r["label_sha256"] for r in manifest["image_records"]}
        reports.append(dict(wall_seconds=elapsed, input_wait_seconds=waits,
            export_seconds=exports, write_seconds=writes, finalize_seconds=finalize,
            label_hashes=labels))
    Path(args.result).write_text(json.dumps(dict(warmup_seconds=warm_seconds, runs=reports)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-src", required=True)
    parser.add_argument("--selection", required=True, help="Phase 21.P selection.json")
    parser.add_argument("--checkpoint", required=True, help="Formal Stage 2 full checkpoint")
    parser.add_argument("--teacher-manifest", required=True, help="Phase 21.P saved labels manifest")
    parser.add_argument("--image-root", required=True, help="COCO train2014 directory")
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--output", help="New JSON report path")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--work", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--config", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    import numpy as np
    root = Path(__file__).resolve().parents[1]
    forwarded = ["--reference-src", str(Path(args.reference_src).resolve()),
        "--selection", str(Path(args.selection).resolve()), "--checkpoint", str(Path(args.checkpoint).resolve()),
        "--teacher-manifest", str(Path(args.teacher_manifest).resolve()),
        "--image-root", str(Path(args.image_root).resolve()), "--repeats", str(args.repeats)]
    with tempfile.TemporaryDirectory(prefix="stage3-pipeline-benchmark-") as tmp:
        tmp = Path(tmp)
        results = {}
        for name, source in (("reference", Path(args.reference_src).resolve()), ("public", root / "src")):
            work = tmp / name
            work.mkdir()
            output = work / "result.json"
            env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       TORCHINDUCTOR_CACHE_DIR=str(tmp / ("inductor-" + name)))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *forwarded,
                "--worker", "--work", str(work), "--result", str(output),
                "--config", str(root / "configs/superpoint_coco_stage3.yaml")], env=env, check=True)
            results[name] = json.loads(output.read_text())
        expected = results["reference"]["runs"][0]["label_hashes"]
        for value in results.values():
            for run in value["runs"]:
                if run.pop("label_hashes") != expected:
                    raise ValueError("saved teacher label hashes differ")
            value["median_wall_seconds"] = float(np.median([r["wall_seconds"] for r in value["runs"]]))
        report = dict(schema="stage3_pipeline_benchmark_v1", images=24, selection_sha256=SELECTION_SHA,
            parent_sha256=PARENT_SHA, label_hashes_match=True, results=results,
            public_over_reference=results["public"]["median_wall_seconds"] / results["reference"]["median_wall_seconds"])
        if args.output:
            with Path(args.output).open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
