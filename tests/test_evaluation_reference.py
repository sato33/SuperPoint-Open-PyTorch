"""Opt-in comparisons against an explicitly supplied read-only reference source."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from superpoint_open.model import SuperPoint


# These arrays encode discrete selected coordinates and correspondence order
# even when OpenCV or the evaluation runner represents them as floats.
DISCRETE_FIELDS = {"keypoints", "repeatability_keypoints", "match_indices"}


def compare(a, b, field=None):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            compare(a[key], b[key], key)
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y, field)
    elif isinstance(a, np.ndarray):
        if field in DISCRETE_FIELDS or a.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b, strict=True)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7, equal_nan=True)
    elif isinstance(a, (float, np.floating)):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-7, nan_ok=True)
    else:
        assert a == b


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_reference_evaluation_fixture(tmp_path, device):
    reference = os.environ.get("SUPERPOINT_EVAL_REFERENCE_SRC")
    if not reference or (device.startswith("cuda") and os.environ.get("SUPERPOINT_EVAL_CUDA_TEST") != "1"):
        pytest.skip("explicit reference source and CUDA opt-in required")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    torch.manual_seed(7)
    model = SuperPoint(channels=(4, 4, 8, 8, 8)).eval()
    state = tmp_path / "model.pth"
    torch.save(model.state_dict(), state)
    outputs = []
    for name, source in (("reference", reference), ("public", root / "src")):
        output = tmp_path / (name + ".pt")
        env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, str(root / "tests/evaluation_reference_worker.py"),
            "--state", str(state), "--output", str(output), "--device", device], env=env, check=True)
        outputs.append(torch.load(output, weights_only=False))
    compare(*outputs)
