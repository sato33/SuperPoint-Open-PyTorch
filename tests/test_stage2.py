"""Small Stage 2 fixtures. No COCO download or full training is performed."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from superpoint_open.coco import load_coco_stage2_cohorts
from superpoint_open.model import MagicPoint
from superpoint_open.storage import sha256_file, sha256_value
from superpoint_open.teacher_data import calibrate_teachers, generate_teachers
from superpoint_open.teachers import ha100_score_map, positive_nms_candidates, sample_ha_sequence
from superpoint_open.training.stage2 import train_stage2
from superpoint_open.training.stage2_data import TeacherDataset, border8_keep_points
from superpoint_open.training.stage2_recipe import resolve_stage2_recipe
from superpoint_open.training.selection import (ARTIFICIAL_CONDITIONS, ARTIFICIAL_THRESHOLDS,
    CANDIDATE_STEPS, COHORT_COUNTS, select_checkpoint, verify_metric_counts)
from superpoint_open.training.stage2_evaluation import select_and_export
from superpoint_open.weights import load_weights, save_weights


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = tmp_path_factory.mktemp("stage2")
    images = root / "images"
    labels = root / "teachers"
    images.mkdir()
    (labels / "labels").mkdir(parents=True)
    rng = np.random.default_rng(29)
    rows = []
    for i in range(2):
        name = f"image{i}.png"
        cv2.imwrite(str(images / name), rng.integers(0, 256, (55 + i * 8, 85, 3), dtype=np.uint8))
        points = np.asarray([[8, 8], [16, 16], [40, 32], [100, 80]], np.uint16)
        path = labels / "labels" / f"{i}.npz"
        np.savez_compressed(path, points=points, scores=np.asarray([.8, .7, .6, .5], np.float32),
                            coordinate_order=np.asarray("xy"), image_id=np.asarray(name))
        rows.append({"image_id": name, "file": f"labels/{i}.npz", "sha256": sha256_file(path),
                     "input_image_sha256": sha256_file(images / name)})
    (labels / "manifest.json").write_text(json.dumps({"schema_version": 1, "status": "COMPLETED",
        "dataset_id": "custom_stage2_v1", "image_count": len(rows), "labels": rows}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        model = MagicPoint(channels=(8, 8, 16, 16, 16))
    weights = root / "initial.pth"
    save_weights(model, weights)
    return root, images, labels, weights


def recipe(**kwargs):
    return resolve_stage2_recipe(seed=7, learning_rate=.0003, batch_size=1, updates=4, **kwargs)


def run(sample, name, **kwargs):
    root, images, labels, weights = sample
    return train_stage2(data_root=images, teachers=labels, output=root / name, config=recipe(),
                        initialize=kwargs.pop("initialize", weights), **kwargs)


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_states_equal(a, b):
    assert set(a) == set(b)
    for key in a:
        assert torch.equal(a[key], b[key]), key


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b)
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            assert_tree_equal(left, right)
    else:
        assert a == b


def test_fixed_metadata_and_border():
    cohorts = load_coco_stage2_cohorts()
    assert (len(cohorts.training), len(cohorts.calibration), len(cohorts.trajectory)) == (75824, 256, 256)
    points, mask = border8_keep_points(torch.tensor([[7., 20.], [8., 20.], [311., 231.],
        [312., 231.], [8.5, 8.5], [float("nan"), 10.], [-.1, 20.]]))
    assert mask.tolist() == [False, True, True, False, True, False, False]
    assert points.tolist() == [[8., 20.], [311., 231.], [8., 8.]]


def test_cpu_resume_and_export(sample):
    root, _, _, _ = sample
    assert run(sample, "continuous")["updates"] == 4
    assert run(sample, "paused", stop_after=2)["status"] == "PAUSED"
    assert run(sample, "resumed", initialize=None, resume=root / "paused/update-00000002.pt")["updates"] == 4
    a = checkpoint(root / "continuous/update-00000004.pt")
    b = checkpoint(root / "resumed/update-00000004.pt")
    assert_states_equal(a["model_state"], b["model_state"])
    assert torch.equal(a["rng_state"]["torch_cpu"], b["rng_state"]["torch_cpu"])
    assert a["draw_position"] == b["draw_position"]
    for key, state in a["optimizer_state"]["state"].items():
        assert_states_equal(state, b["optimizer_state"]["state"][key])
    assert_states_equal(a["model_state"], load_weights(root / "resumed/magicpoint.pth").state_dict())
    with pytest.raises(ValueError, match="configuration"):
        train_stage2(data_root=sample[1], teachers=sample[2], output=root / "bad_resume",
                     config=resolve_stage2_recipe(seed=8, batch_size=1, updates=4, learning_rate=.0003),
                     resume=root / "paused/update-00000002.pt")


def test_spawn_prefetch_resume(sample):
    root, images, labels, weights = sample
    config = resolve_stage2_recipe(seed=7, learning_rate=.0003, batch_size=1, updates=2, workers=1)
    common = dict(data_root=images, teachers=labels, config=config, device="cpu")
    train_stage2(**common, output=root / "workers_full", initialize=weights)
    train_stage2(**common, output=root / "workers_pause", initialize=weights, stop_after=1)
    train_stage2(**common, output=root / "workers_resume", resume=root / "workers_pause/update-00000001.pt")
    a = checkpoint(root / "workers_full/update-00000002.pt")
    b = checkpoint(root / "workers_resume/update-00000002.pt")
    assert_states_equal(a["model_state"], b["model_state"])
    assert a["draw_position"] == b["draw_position"]


def test_worker_count_does_not_change_stage2_training(sample, monkeypatch):
    root, images, labels, weights = sample
    results = {}
    inputs = {}
    original_forward = MagicPoint.forward
    for workers in (0, 8):
        captured = []
        def capture_forward(model, image):
            captured.append(image.detach().cpu().contiguous().numpy().tobytes())
            return original_forward(model, image)
        monkeypatch.setattr(MagicPoint, "forward", capture_forward)
        config = resolve_stage2_recipe(seed=7, learning_rate=.0003, batch_size=1,
                                       updates=2, workers=workers)
        results[workers] = train_stage2(data_root=images, teachers=labels,
            output=root / f"worker-equivalence-{workers}", config=config,
            initialize=weights, device="cpu")
        inputs[workers] = captured
    assert results[0]["status"] == results[8]["status"] == "COMPLETED"
    a = checkpoint(root / "worker-equivalence-0/update-00000002.pt")
    b = checkpoint(root / "worker-equivalence-8/update-00000002.pt")
    assert_states_equal(a["model_state"], b["model_state"])
    assert inputs[0] == inputs[8]
    assert_tree_equal(a["optimizer_state"], b["optimizer_state"])
    assert a["draw_position"] == b["draw_position"]
    assert a["rng_state"]["python"] == b["rng_state"]["python"]
    assert a["rng_state"]["numpy"] == b["rng_state"]["numpy"]
    assert torch.equal(a["rng_state"]["torch_cpu"], b["rng_state"]["torch_cpu"])
    assert a["rng_state"]["torch_cuda"] == b["rng_state"]["torch_cuda"]
    assert (root / "worker-equivalence-0/draws.jsonl").read_bytes() == \
           (root / "worker-equivalence-8/draws.jsonl").read_bytes()
    assert (root / "worker-equivalence-0/training.jsonl").read_bytes() == \
           (root / "worker-equivalence-8/training.jsonl").read_bytes()
    paused = root / "worker-equivalence-pause"
    train_stage2(data_root=images, teachers=labels,
        output=paused, config=resolve_stage2_recipe(seed=7, learning_rate=.0003,
        batch_size=1, updates=2, workers=0), initialize=weights, stop_after=1, device="cpu")
    resume_output = root / "worker-equivalence-resume"
    subprocess.run([sys.executable, "scripts/train_magicpoint.py", "--resume",
                    str(paused / "update-00000001.pt"), "--workers", "8",
                    "--output", str(resume_output)], check=True, capture_output=True)
    receipt = json.loads((resume_output / "resume_link.json").read_text())
    resolved = json.loads((resume_output / "resolved_config.json").read_text())
    assert receipt["sha256"] == resolved["resume_sha256"] == sha256_file(paused / "update-00000001.pt")
    assert resolved["config"]["data"]["sampling"]["workers"] == 8
    resumed = checkpoint(root / "worker-equivalence-resume/update-00000002.pt")
    assert_states_equal(b["model_state"], resumed["model_state"])
    assert_tree_equal(b["optimizer_state"], resumed["optimizer_state"])
    assert b["draw_position"] == resumed["draw_position"]


def test_stage2_recipe_keeps_worker_override_formal():
    assert resolve_stage2_recipe()["data"]["sampling"]["workers"] == 8
    assert resolve_stage2_recipe(workers=0)["profile"] == "formal"
    assert resolve_stage2_recipe(workers=8)["profile"] == "formal"


def test_custom_initialization(sample):
    root, images, labels, _ = sample
    other = root / "other.pth"
    save_weights(MagicPoint(channels=(4, 4, 8, 8, 8)), other)
    result = train_stage2(data_root=images, teachers=labels, output=root / "custom_init",
        config=resolve_stage2_recipe(seed=9, batch_size=1, updates=1), initialize=other)
    assert result["status"] == "COMPLETED" and not result["formal_recipe"]
    assert load_weights(root / "custom_init/magicpoint.pth").channels == (4, 4, 8, 8, 8)


def test_generate_calibrate_resume_protection(sample, monkeypatch):
    import superpoint_open.teacher_data as td
    root, images, _, weights = sample
    receipt = root / "calibration.json"
    result = calibrate_teachers(image_root=images, weights=weights, output=receipt,
                                target_points_per_view=1)
    assert result["calibration"]["target_total_points"] == 2
    real = td.ha100_score_map
    calls = []
    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("fixture interruption")
        return real(*args, **kwargs)
    monkeypatch.setattr(td, "ha100_score_map", interrupted)
    out = root / "generated"
    with pytest.raises(RuntimeError, match="interruption"):
        generate_teachers(image_root=images, weights=weights, output=out, calibration=receipt)
    first = next((out / "labels").glob("*.npz"))
    original = sha256_file(first)
    monkeypatch.setattr(td, "ha100_score_map", real)
    manifest = generate_teachers(image_root=images, weights=weights, output=out, calibration=receipt, resume=True)
    assert manifest["image_count"] == 2 and sha256_file(first) == original
    with pytest.raises(FileExistsError):
        generate_teachers(image_root=images, weights=weights, output=out, calibration=receipt, resume=True)
    assert len(TeacherDataset(images, out)) == 2


def test_generate_with_direct_threshold_has_consistent_lineage(sample):
    root, images, _, weights = sample
    output = root / "direct-threshold"
    manifest = generate_teachers(image_root=images, weights=weights, output=output,
                                 threshold=.05, device="cpu")
    assert manifest["image_count"] == 2
    assert manifest["calibration_sha256"] is None
    assert len(TeacherDataset(images, output)) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_resume(sample):
    root, _, _, _ = sample
    assert run(sample, "cuda_continuous", device="cuda", deterministic=True)["updates"] == 4
    run(sample, "cuda_paused", device="cuda", deterministic=True, stop_after=2)
    run(sample, "cuda_resumed", device="cuda", deterministic=True, initialize=None,
        resume=root / "cuda_paused/update-00000002.pt")
    a = checkpoint(root / "cuda_continuous/update-00000004.pt")
    b = checkpoint(root / "cuda_resumed/update-00000004.pt")
    assert_states_equal(a["model_state"], b["model_state"])
    assert a["draw_position"] == b["draw_position"]


def synthetic_metrics(specs):
    rows = []
    for step in CANDIDATE_STEPS:
        edge_counts = {group: {f"top{k}": [[1, 10]] * count for k in (1000, 2000)}
                       for group, count in COHORT_COUNTS.items()}
        edges = {group: {"top1000": .1, "top2000": .1} for group in COHORT_COUNTS}
        artificial = [{"condition_id": cond, "threshold": t, "detections": 3}
                      for cond in ARTIFICIAL_CONDITIONS for t in ARTIFICIAL_THRESHOLDS]
        rows.append({"step": step, "checkpoint_sha256": specs[str(step)]["sha256"],
            "pooled_ha100_cm200_r3": .8, "trajectory_counts": {"eligible": 100, "matched_3": 80,
            "error_count_le5": 90, "error_count_le1": 45, "squared_error_sum_le5": 90.0},
            "edge8_fraction": edges, "edge8_counts": edge_counts,
            "artificial_boundary_detections": artificial, "conditional_cdf_at_1": .5, "matched_rmse": 1.0})
    return {"schema_version": 1, "status": "COMPLETED", "candidates": rows}


def test_selection_and_export(sample):
    root, _, _, _ = sample
    model = load_weights(sample[3])
    original = {"format": "superpoint_open.training_checkpoint", "schema_version": 1,
                "checkpoint_kind": "full_training_checkpoint", "stage": "stage2_magicpoint",
                "model_type": "magicpoint", "run_id": "synthetic", "initial_state_sha256": "fixture",
                "data_identity": {}, "config_sha256": "fixture", "model_state": model.state_dict()}
    specs = {}
    for step in CANDIDATE_STEPS:
        payload = copy.deepcopy(original)
        payload.update(update=step, checkpoint_id=f"update-{step:08d}")
        path = root / f"candidate-{step}.pt"
        torch.save(payload, path)
        specs[str(step)] = {"path": path.name, "sha256": sha256_file(path)}
    candidates = root / "candidates.json"
    candidates.write_text(json.dumps(specs))
    metrics = synthetic_metrics(specs)
    verify_metric_counts(metrics)
    assert select_checkpoint(metrics)["winner_step"] == 1000
    metrics["candidates"][2]["edge8_fraction"]["coco_monitor"] = {"top1000": .0, "top2000": .0}
    for key in ("top1000", "top2000"):
        metrics["candidates"][2]["edge8_counts"]["coco_monitor"][key] = [[0, 10]] * 191
    metrics_path = root / "metrics.json"
    metrics_path.write_text(json.dumps(metrics))
    decision = select_and_export(metrics_path=metrics_path, candidates=candidates,
                                 output=root / "selected", aggregate_only=True)
    assert decision["winner_step"] == 5000
    if os.environ.get("SUPERPOINT_STAGE2_REFERENCE"):
        env = dict(os.environ, PYTHONPATH=os.environ["SUPERPOINT_STAGE2_REFERENCE"], PYTHONDONTWRITEBYTECODE="1")
        code = ("import json,sys; from superpoint_open.training.selection import select_checkpoint; "
                "print(json.dumps(select_checkpoint(json.load(open(sys.argv[1])))))")
        expected = json.loads(subprocess.check_output([sys.executable, "-c", code, str(metrics_path)], env=env))
        assert all(decision[k] == value for k, value in expected.items())
    assert_states_equal(original["model_state"], load_weights(root / "selected/magicpoint.pth").state_dict())
    with pytest.raises(ValueError):
        select_and_export(metrics_path=metrics_path, candidates=candidates, output=root / "unsealed")


@pytest.mark.skipif(not os.environ.get("SUPERPOINT_STAGE2_REFERENCE"), reason="Private reference not supplied")
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_private_ha_and_loss_reference(sample, device):
    from superpoint_open.teacher_data import configure_device
    root, images, _, weights = sample
    target = configure_device(device)
    model = load_weights(weights, expected_model_type="magicpoint").to(target, memory_format=torch.channels_last)
    from superpoint_open.coco import read_coco_stage2_image
    image = read_coco_stage2_image(images / "image0.png")[None].to(target, memory_format=torch.channels_last)
    transforms, seed, digest = sample_ha_sequence("COCO_train2014_000000000001")
    score, coverage = ha100_score_map(model, image, transforms.to(target))
    points, values = positive_nms_candidates(score)
    path = root / f"oracle-{device}.pt"
    reference = Path(os.environ["SUPERPOINT_STAGE2_REFERENCE"]).resolve()
    env = dict(os.environ, PYTHONPATH=str(reference), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(Path(__file__).with_name("reference_stage2_oracle.py")),
                    str(images / "image0.png"), str(weights), device, str(path), str(sample[2])], env=env, check=True)
    ref = checkpoint(path)
    assert seed == ref["seed"] and digest == ref["digest"]
    assert torch.equal(score.cpu(), ref["score"])
    assert torch.equal(coverage.cpu(), ref["coverage"])
    assert torch.equal(points.cpu(), ref["points"])
    assert torch.equal(values.cpu(), ref["values"])
    from superpoint_open.teachers import calibrate_ha_threshold
    assert calibrate_ha_threshold([values.cpu()] * 256) == ref["calibration"]
    aug = TeacherDataset(images, sample[2], seed=7)[(0, 3)]
    for key, value in ref["augmentation"].items():
        assert torch.equal(aug[key], value), key
    from superpoint_open.training.losses import full_hard_ce_65
    torch.manual_seed(123)
    logits = torch.randn((1, 65, 3, 4), requires_grad=True)
    labels = torch.zeros((1, 24, 32)); labels[0, 9, 9] = labels[0, 10, 10] = 1
    torch.manual_seed(9)
    loss = full_hard_ce_65(logits, labels, torch.ones_like(labels))
    loss.backward()
    assert torch.equal(loss.detach(), ref["loss"])
    assert torch.equal(logits.grad, ref["gradient"])


@pytest.mark.skipif(not os.environ.get("SUPERPOINT_STAGE2_REFERENCE"), reason="Private reference not supplied")
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_private_three_update_training(sample, device):
    root, images, labels, weights = sample
    reference = Path(os.environ["SUPERPOINT_STAGE2_REFERENCE"]).resolve()
    env = dict(os.environ, PYTHONPATH=str(reference), PYTHONDONTWRITEBYTECODE="1")
    oracle = root / f"train-oracle-{device}.pt"
    subprocess.run([sys.executable, str(Path(__file__).with_name("reference_stage2_train_oracle.py")),
                    str(images), str(labels), str(weights), device, str(oracle)], env=env, check=True)
    config = resolve_stage2_recipe(seed=0, batch_size=1, updates=3)
    output = root / f"train-compare-{device}"
    train_stage2(data_root=images, teachers=labels, initialize=weights, output=output,
                 config=config, device=device, deterministic=device == "cuda")
    ours = checkpoint(output / "update-00000003.pt")
    theirs = checkpoint(oracle)
    assert_states_equal(ours["model_state"], theirs["model_state"])
    for key, state in ours["optimizer_state"]["state"].items():
        assert_states_equal(state, theirs["optimizer_state"]["state"][key])
    assert torch.equal(ours["rng_state"]["torch_cpu"], theirs["torch_rng"])
    assert torch.equal(ours["data_loader_generator_state"], theirs["loader_rng"])


def test_selection_evidence_reaggregation():
    from superpoint_open.evaluation import (canonical_sha256, STAGE2_TRAJECTORY_PROTOCOL_ID,
        STAGE2_EDGE_PROTOCOL_ID, STAGE2_ARTIFICIAL_PROTOCOL_ID)
    from superpoint_open.training.stage2_evaluation import _candidate_summary
    directions = {"eligible": 10, "matched_3": 8, "error_count_le5": 9, "error_count_le1": 4,
                  "squared_error_sum_le5": 9.0, "matched_1": 4, "target_count": 10}
    trajectory = [{"image_id": f"image{i}", "selected_count_clean": 10, "selected_count_warp": 10,
                   "directions": {"clean_to_warp": directions.copy(), "warp_to_clean": directions.copy()}}
                  for i in range(256)]
    edge = [{"group": group, "image_id": f"{group}-{i}", "top1000": [1, 10], "top2000": [1, 10]}
            for group, n in COHORT_COUNTS.items() for i in range(n)]
    artificial = [{"condition_id": cond, "threshold": t, "detections": 5, "artifact_detections": 3}
                  for cond in ARTIFICIAL_CONDITIONS for t in ARTIFICIAL_THRESHOLDS]
    evidence, candidates = {}, []
    for step in CANDIDATE_STEPS:
        sha = str(step)
        candidates.append(_candidate_summary(step, sha, {}, trajectory, edge, artificial))
        row = {"step": step, "checkpoint_sha256": sha,
               "protocols": {"trajectory": STAGE2_TRAJECTORY_PROTOCOL_ID, "edge": STAGE2_EDGE_PROTOCOL_ID,
                             "artificial_boundary": STAGE2_ARTIFICIAL_PROTOCOL_ID},
               "trajectory_rows": copy.deepcopy(trajectory), "edge_rows": edge,
               "artificial_boundary_rows": artificial}
        row["evidence_sha256"] = canonical_sha256(row)
        evidence[str(step)] = row
    metrics = {"schema_version": 1, "candidates": candidates, "per_image_evidence": evidence,
               "per_image_evidence_sha256": canonical_sha256(evidence)}
    verify_metric_counts(metrics, require_per_image=True)
    evidence["1000"]["trajectory_rows"][0]["directions"]["clean_to_warp"]["matched_3"] = 7
    with pytest.raises(ValueError, match="digest"):
        verify_metric_counts(metrics, require_per_image=True)


@pytest.mark.skipif(not (os.environ.get("SUPERPOINT_STAGE2_SAVED_RUN") and
                         os.environ.get("SUPERPOINT_STAGE2_INVENTORY")),
                    reason="Saved formal run and inventory not supplied")
def test_saved_formal_selection(tmp_path):
    from superpoint_open.training.stage2_evaluation import load_candidate
    run_dir = Path(os.environ["SUPERPOINT_STAGE2_SAVED_RUN"]).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    specs = {}
    for step in CANDIDATE_STEPS:
        row = manifest["training"]["checkpoints"][f"update-{step:08d}"]
        specs[str(step)] = {"path": str(run_dir / "checkpoints" / f"update-{step:08d}.pt"),
                            "sha256": row["sha256"]}
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(specs))
    output = tmp_path / "selected"
    result = select_and_export(metrics_path=run_dir / "candidate_metrics.json", candidates=candidates,
                               output=output, inventory_root=os.environ["SUPERPOINT_STAGE2_INVENTORY"])
    assert result["winner_step"] == 15000
    winner = result["winner_step"]
    model, _ = load_candidate(specs[str(winner)]["path"], specs[str(winner)]["sha256"], winner)
    assert_states_equal(model.state_dict(), load_weights(output / "magicpoint.pth").state_dict())
    if os.environ.get("SUPERPOINT_STAGE2_REFERENCE"):
        env = dict(os.environ, PYTHONPATH=os.environ["SUPERPOINT_STAGE2_REFERENCE"], PYTHONDONTWRITEBYTECODE="1")
        code = ("import json,sys; from superpoint_open.training.selection import select_checkpoint; "
                "print(json.dumps(select_checkpoint(json.load(open(sys.argv[1])))))")
        reference = json.loads(subprocess.check_output([sys.executable, "-c", code,
                               str(run_dir / "candidate_metrics.json")], env=env))
        assert all(result[k] == v for k, v in reference.items())


def test_legacy_resume_lineage(tmp_path):
    from superpoint_open.training.stage2_evaluation import _verify_legacy_lineage, Stage2EvaluationError
    specs = {step: {"sha256": str(step)} for step in CANDIDATE_STEPS}
    owners = {step: "first" if step <= 3000 else "last" for step in CANDIDATE_STEPS}
    def part(run_id, steps, start, status):
        return {"run_id": run_id, "status": status, "formal": True, "config_sha256": "config",
                "source_sha256": "source", "inputs": {}, "training": {"stage": "stage2_magicpoint",
                "mode": "formal", "start_update": start, "optimizer_updates": 15000,
                "completed_target_updates": status == "COMPLETED", "checkpoints": {
                    f"update-{s:08d}": {"update": s, "path": f"{s}.pt", "sha256": str(s)} for s in steps}}}
    first = tmp_path / "first.json"
    first.write_text(json.dumps(part("first", (0, 1000, 3000), 0, "INCOMPLETE")))
    last = part("last", (5000, 7000, 10000, 15000), 3000, "COMPLETED")
    last["resumed_from"] = {"run_id": "first", "update": 3000, "checkpoint_id": "update-00003000",
                            "path": "3000.pt", "sha256": "3000", "manifest_sha256": sha256_file(first)}
    (tmp_path / "last.json").write_text(json.dumps(last))
    lineage = tmp_path / "lineage.json"
    lineage.write_text(json.dumps({"first": "first.json", "last": "last.json"}))
    _verify_legacy_lineage(lineage, owners, specs)
    first.write_text(first.read_text() + " ")
    with pytest.raises(Stage2EvaluationError, match="digest"):
        _verify_legacy_lineage(lineage, owners, specs)


def test_public_selection_resume_workers_preserves_config_checks(sample, tmp_path):
    from superpoint_open.training.run_selection import discover_candidates
    from superpoint_open.training.stage2_evaluation import candidate_specs
    from superpoint_open.training.stage3_pipeline import verified_stage2

    parent, resumed = (tmp_path / name for name in ("parent", "resumed"))
    parent.mkdir()
    resumed.mkdir()
    split = 5000
    model_state = load_weights(sample[3]).state_dict()
    for step in CANDIDATE_STEPS:
        path = (parent if step <= split else resumed) / f"update-{step:08d}.pt"
        config = resolve_stage2_recipe(workers=0 if step <= split else 8)
        torch.save({"format": "superpoint_open.training_checkpoint", "schema_version": 1,
                    "checkpoint_kind": "full_training_checkpoint", "stage": "stage2_magicpoint",
                    "model_type": "magicpoint", "run_id": "synthetic", "initial_state_sha256": "fixture",
                    "data_identity": {"cohort": "formal"}, "config_sha256": sha256_value(config),
                    "config": config, "model_state": model_state, "formal_recipe": True, "mode": "formal",
                    "semantics_version": "stage2_border8_full_hard_ce_no_validation_v1",
                    "update": step, "checkpoint_id": f"update-{step:08d}"}, path)
    anchor = parent / f"update-{split:08d}.pt"
    link = {"checkpoint": f"../parent/{anchor.name}", "update": split, "sha256": sha256_file(anchor)}
    (parent / "run.json").write_text('{"status":"PAUSED","updates":5000}')
    (resumed / "run.json").write_text('{"status":"COMPLETED","updates":15000}')
    (resumed / "resume_link.json").write_text(json.dumps(link))
    with discover_candidates(resumed) as (candidates, lineage):
        assert tuple(candidate_specs(candidates, lineage=lineage)) == CANDIDATE_STEPS

    path = resumed / "update-00015000.pt"
    payload = checkpoint(path)
    payload["config"]["seed"] = 1
    torch.save(payload, path)
    with discover_candidates(resumed) as (candidates, lineage):
        with pytest.raises(ValueError, match="configuration digest"):
            candidate_specs(candidates, lineage=lineage)
    payload["config_sha256"] = sha256_value(payload["config"])
    torch.save(payload, path)
    with discover_candidates(resumed) as (candidates, lineage):
        with pytest.raises(ValueError, match="training lineage"):
            candidate_specs(candidates, lineage=lineage)
    payload.update(formal_recipe=False, mode="custom")
    torch.save(payload, path)
    with discover_candidates(resumed) as (candidates, lineage):
        with pytest.raises(ValueError, match="requires formal"):
            candidate_specs(candidates, lineage=lineage)
    selected = resumed / "selected"
    selected.mkdir()
    (selected / "selection.json").write_text('{"scope":"aggregate_only"}')
    with pytest.raises(ValueError, match="requires a formal Stage 2 selection"):
        verified_stage2(resumed)
