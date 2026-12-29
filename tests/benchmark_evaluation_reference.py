"""Compare small CUDA performance runs in isolated reference and public processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def worker(args):
    import torch
    from superpoint_open.model import SuperPoint
    from superpoint_open.evaluation_runtime import benchmark_feature_pipeline

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dtype = getattr(torch, args.dtype)
    model = SuperPoint().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device="cuda:0", dtype=dtype)
    h, w = args.size
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
    image = (((x * 3 + y * 7 + (x * y) % 17) % 255).to(dtype) / 254)[None, None]
    other = torch.flip(image, (-1,))
    result = benchmark_feature_pipeline(model, image, image_pair=(image, other), warmup=args.warmup,
        repeats=args.repeats, compile_model=args.compile)
    result.pop("model_identity", None)
    Path(args.output).write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-src", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--dtype", help=argparse.SUPPRESS)
    parser.add_argument("--compile", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    root = Path(__file__).resolve().parents[1]
    cases = [(240, 320, "float32", False), (240, 320, "float16", False),
             (240, 320, "float16", True), (480, 640, "float32", False),
             (720, 1280, "float16", False)]
    report = {"schema": "evaluation_reference_benchmark_v1", "warmup": args.warmup,
              "repeats": args.repeats, "cases": []}
    sha = hashlib.sha256()
    with Path(args.checkpoint).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    report["checkpoint_sha256"] = sha.hexdigest()
    with tempfile.TemporaryDirectory(prefix="evaluation-benchmark-") as directory:
        tmp = Path(directory)
        for h, w, dtype, compile_model in cases:
            case = dict(size=[h, w], dtype=dtype, compile=compile_model)
            for name, source in (("reference", Path(args.reference_src).resolve()), ("public", root / "src")):
                out = tmp / "result.json"
                env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCHINDUCTOR_CACHE_DIR=str(tmp / ("cache-" + name)))
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                    "--reference-src", str(args.reference_src), "--checkpoint", str(Path(args.checkpoint).resolve()),
                    "--output", str(out), "--size", str(h), str(w), "--dtype", dtype,
                    "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
                if compile_model:
                    cmd.append("--compile")
                subprocess.run(cmd, env=env, check=True)
                data = json.loads(out.read_text())
                case[name] = {k: data[k] for k in ("measurements", "memory", "compile_profile",
                    "environment", "timing_methods", "precision", "device")}
            report["cases"].append(case)
    with Path(args.output).open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
