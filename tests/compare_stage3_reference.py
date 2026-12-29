"""Compare small Stage 3 probes against an explicitly supplied reference source tree."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--reference-src", required=True, help="Reference installation's src directory")
parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="stage3-comparison-") as temporary:
    tmp = Path(temporary)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", TORCHINDUCTOR_CACHE_DIR=str(tmp / "inductor"))
    results, numerical = [], []
    for name, source in (("public", root / "src"), ("reference", Path(args.reference_src).resolve())):
        local = dict(env, PYTHONPATH=str(source))
        output = tmp / f"{name}.npz"
        subprocess.run([sys.executable, str(root / "tests/stage3_reference_worker.py"),
                        "--device", args.device, "--output", str(output)], env=local, check=True)
        numerical.append(subprocess.check_output(
            [sys.executable, str(root / "tests/stage3_calibration_worker.py")], env=local, text=True))
        results.append(output)
    with np.load(results[0], allow_pickle=False) as a, np.load(results[1], allow_pickle=False) as b:
        differences = [k for k in a.files if k != "seconds" and not np.array_equal(a[k], b[k])]
        print(json.dumps({"device": args.device, "arrays": len(a.files) - 1,
            "differences": differences, "calibration_and_gates_equal": numerical[0] == numerical[1],
            "public_seconds": a["seconds"].tolist(), "reference_seconds": b["seconds"].tolist()}, indent=2))
        if differences or numerical[0] != numerical[1]:
            raise SystemExit(1)
