"""Small CLI checks for checkpoint defaults and run-based selection discovery."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from superpoint_open.model import MagicPoint
from superpoint_open.shapes import generate_shapes, load_shapes_config
from superpoint_open.storage import sha256_file
from superpoint_open.training.run_selection import discover_candidates
from superpoint_open.weights import save_weights

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train_magicpoint.py"), *map(str, args)],
                            env=env, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("stage", [1, 2])
def test_resume_restores_cli_settings(tmp_path, stage):
    if stage == 1:
        data = tmp_path / "shapes"
        generate_shapes(data, load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml"), fixture=True)
        inputs = ["--data-root", data]
    else:
        data, labels = tmp_path / "images", tmp_path / "labels"
        data.mkdir()
        (labels / "labels").mkdir(parents=True)
        image = data / "sample.png"
        cv2.imwrite(str(image), np.random.default_rng(2).integers(0, 256, (64, 96, 3), dtype=np.uint8))
        label = labels / "labels/0.npz"
        np.savez_compressed(label, points=np.array([[16, 16]], np.uint16),
                            scores=np.array([.5], np.float32), coordinate_order=np.asarray("xy"),
                            image_id=np.asarray("sample.png"))
        (labels / "manifest.json").write_text(json.dumps({"schema_version": 1, "status": "COMPLETED",
            "dataset_id": "custom_stage2_v1", "image_count": 1, "labels": [{"image_id": "sample.png",
            "file": "labels/0.npz", "sha256": sha256_file(label), "input_image_sha256": sha256_file(image)}]}))
        weights = tmp_path / "initial.pth"
        save_weights(MagicPoint(channels=(4, 4, 8, 8, 8)), weights)
        inputs = ["--stage", 2, "--data-root", data, "--teachers", labels, "--initialize", weights]
    common = ["--updates", 3, "--batch-size", 1, "--seed", 7, "--workers", 0, "--deterministic"]
    full, partial = tmp_path / "full", tmp_path / "partial"
    cli(*inputs, *common, "--output", full)
    cli(*inputs, *common, "--output", partial, "--stop-after", 1)
    result = cli("--resume", partial / "update-00000001.pt")
    resumed = Path(result["output"])
    a, b = state(full / "update-00000003.pt"), state(resumed / "update-00000003.pt")
    assert a["config"] == b["config"] and a["device"] == b["device"]
    assert b["cudnn_deterministic"] is True
    assert all(torch.equal(v, b["model_state"][k]) for k, v in a["model_state"].items())
    assert a["draw_position"] == b["draw_position"]
    if stage == 2:
        link = json.loads((resumed / "resume_link.json").read_text())
        assert link["sha256"] == sha256_file(partial / "update-00000001.pt")


def test_discover_resumed_public_run(tmp_path):
    from superpoint_open.training.selection import CANDIDATE_STEPS
    first, last = tmp_path / "first", tmp_path / "last"
    first.mkdir()
    last.mkdir()
    (first / "run.json").write_text(json.dumps({"status": "PAUSED"}))
    (last / "run.json").write_text(json.dumps({"status": "COMPLETED", "updates": 15000}))
    for step in CANDIDATE_STEPS:
        root = first if step <= 3000 else last
        (root / f"update-{step:08d}.pt").write_bytes(str(step).encode())
    checkpoint = first / "update-00003000.pt"
    (last / "resume_link.json").write_text(json.dumps({"checkpoint": "../first/" + checkpoint.name,
                                                       "sha256": sha256_file(checkpoint), "update": 3000}))
    with discover_candidates(last) as (path, lineage):
        specs = json.loads(path.read_text())
        assert len(specs) == 6 and lineage is None
        assert Path(specs["1000"]["path"]).parent == first
        assert Path(specs["5000"]["path"]).parent == last
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        with discover_candidates(last):
            pass


@pytest.mark.skipif(not os.environ.get("SUPERPOINT_STAGE2_SAVED_RUN"), reason="Saved run not supplied")
def test_run_only_selects_saved_metrics(tmp_path):
    run = Path(os.environ["SUPERPOINT_STAGE2_SAVED_RUN"]).resolve()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    output = tmp_path / "selected"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/select_magicpoint.py"),
                             "--run", str(run), "--output", str(output)],
                            env=env, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["winner_step"] == 15000
    assert (output / "magicpoint.pth").is_file()


def test_fixed_inventory_identity_rejects_changes():
    from superpoint_open.training.stage2_evaluation import _inventory_from_evidence, Stage2EvaluationError
    with pytest.raises(Stage2EvaluationError, match="identity"):
        _inventory_from_evidence({"per_image_evidence": {"1000": {"edge_rows": []}}})
