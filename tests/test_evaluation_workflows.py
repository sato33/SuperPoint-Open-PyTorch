import json
from pathlib import Path
import subprocess
import shutil
import sys

import cv2
import numpy as np
import pytest
import torch

from superpoint_open.evaluation_paths import EvaluationPaths
from superpoint_open.evaluation_runners import (
    run_hpatches_evaluation, run_megadepth_evaluation, run_scannet_evaluation,
    run_detector_evaluation, verify_evaluation_run,
)
from superpoint_open.evaluation_runtime import (
    PerformanceEvaluationError, _read_performance_image, run_performance_evaluation,
)
from superpoint_open.model import MagicPoint, SuperPoint


@pytest.fixture
def assets(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    sp = SuperPoint(channels=(4, 4, 8, 8, 8)).eval()
    mp = MagicPoint(channels=(4, 4, 8, 8, 8)).eval()
    torch.save(sp.state_dict(), tmp_path / "sp.pth")
    torch.save(mp.state_dict(), tmp_path / "mp.pth")
    return tmp_path


def image(path, seed=0, shape=(64, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    if path.suffix == ".ppm":
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    assert cv2.imwrite(str(path), a)


def paths(root, name, dataset):
    return EvaluationPaths(root, datasets={name: dataset}, output=root / "results")


def test_hpatches_profiles_partial_and_cli(assets):
    root = assets
    seq = root / "hp" / "i_test"
    image(seq / "1.ppm")
    image(seq / "2.ppm", 1)
    np.savetxt(seq / "H_1_2", np.eye(3))
    # No other images or homographies are present.
    p = paths(root, "hpatches", seq.parent)
    result = run_hpatches_evaluation(p, checkpoint_path=str(root / "sp.pth"), run_id="both",
        mode="custom", device="cpu", limit=1, profile="both", top_k=32)
    assert result["artifact_verification"]["status"] == "VERIFIED"
    summary = json.loads((root / "results/hpatches/both/summary.json").read_text())
    assert summary["per_k"]["32"]["matching_profile_id"] == "legacy_global_v2"
    assert summary["exact_3_5_per_k"]["32"]["matching_profile_id"] == "exact_pixel_center_v3"
    assert verify_evaluation_run(p, domain="hpatches", run_id="both")["rows"] == 1
    workspace = root / "work"
    workspace.mkdir()
    cmd = [sys.executable, "scripts/eval_hpatches.py", "--checkpoint", "../sp.pth",
           "--run-id", "exact", "--mode", "custom", "--device", "cpu", "--limit", "1",
           "--dataset-root", str(seq.parent), "--output", str(root / "results"),
           "--workspace", str(workspace), "--profile", "exact", "--top-k", "32"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    with pytest.raises(ValueError, match="requires a descriptor"):
        run_hpatches_evaluation(p, checkpoint_path=str(root / "mp.pth"), run_id="bad",
                                mode="custom", device="cpu", limit=1)


def test_megadepth_partial(assets):
    root = assets
    data = root / "mega"
    image(data / "images/scene/a.png")
    image(data / "images/scene/b.png", 1)
    (data / "pairs.txt").write_text("scene/a.png scene/b.png\nmissing/a.png missing/b.png\n")
    r = "1 0 0 0 1 0 0 0 1"
    (data / "views.txt").write_text(
        f"scene/a.png {r} 0 0 0 PINHOLE 80 64 70 70 40 32\n"
        f"scene/b.png {r} 0.1 0 0 PINHOLE 80 64 70 70 40 32\n"
        "missing/a.png invalid\n")
    p = paths(root, "megadepth", data)
    result = run_megadepth_evaluation(p, checkpoint_path=str(root / "sp.pth"), run_id="mega",
        mode="custom", device="cpu", limit=1, top_k=32)
    assert result["artifact_verification"]["rows"] == 1
    subprocess.run([sys.executable, "scripts/eval_megadepth.py", "--checkpoint", str(root / "sp.pth"),
        "--dataset-root", str(data), "--output", str(root / "results"), "--workspace", str(root),
        "--run-id", "mega_cli", "--mode", "custom", "--device", "cpu", "--limit", "1", "--top-k", "32"],
        check=True, capture_output=True, text=True)


def test_scannet_depth_partial(assets):
    root = assets
    data = root / "scan"
    scene = data / "scene"
    for i in (0, 1):
        image(scene / "color" / f"{i}.png", i)
        (scene / "pose").mkdir(exist_ok=True)
        pose = np.eye(4)
        pose[0, 3] = -0.1 * i
        np.savetxt(scene / "pose" / f"{i}.txt", pose)
        (scene / "depth").mkdir(exist_ok=True)
        cv2.imwrite(str(scene / "depth" / f"{i}.png"), np.full((480, 640), 2000, np.uint16))
    (scene / "intrinsic").mkdir()
    K = np.array([[70., 0, 40], [0, 70, 32], [0, 0, 1]])
    Kd = np.eye(4)
    Kd[:3, :3] = K
    for name, matrix in (("intrinsic_color", Kd), ("intrinsic_depth", Kd),
                         ("extrinsic_color", np.eye(4)), ("extrinsic_depth", np.eye(4))):
        np.savetxt(scene / "intrinsic" / (name + ".txt"), matrix)
    T = np.eye(4)
    T[0, 3] = 0.1
    numbers = " ".join(map(str, [*K.ravel(), *K.ravel(), *T.ravel()]))
    (data / "pairs_calibrated.txt").write_text(
        f"scene/color/0.png scene/color/1.png {numbers}\nmissing invalid\n")
    p = paths(root, "scannet", data)
    result = run_scannet_evaluation(p, checkpoint_path=str(root / "sp.pth"), run_id="scan",
        mode="custom", device="cpu", limit=1, top_k=32, multi_topk=False)
    assert result["artifact_verification"]["rows"] == 2
    summary = json.loads((root / "results/scannet1500/scan/summary.json").read_text())
    assert "depth_diagnostics" in summary
    subprocess.run([sys.executable, "scripts/eval_scannet.py", "--checkpoint", str(root / "sp.pth"),
        "--dataset-root", str(data), "--output", str(root / "results"), "--workspace", str(root),
        "--run-id", "scan_cli", "--mode", "custom", "--device", "cpu", "--limit", "1", "--top-k", "32"],
        check=True, capture_output=True, text=True)


def test_shapes_partial_and_performance(assets):
    root = assets
    data = root / "shapes"
    data.mkdir()
    image(data / "a.png")
    np.savez(data / "a.npz", points=np.array([[20., 20.]]), coordinate_order="xy")
    from superpoint_open.evaluation import sha256_file
    row = dict(sample_id="a", split="test", image="a.png", gt="a.npz",
        image_sha256=sha256_file(data / "a.png"), gt_sha256=sha256_file(data / "a.npz"))
    manifest = dict(dataset_id="synthetic_shapes_half_pixel_v1", generation_mode="fixture",
                    files=[row, {"split": "train"}], split_sha256={"test": "fixture"},
                    ground_truth={"coordinate_order": "xy"})
    (data / "manifest.json").write_text(json.dumps(manifest))
    p = EvaluationPaths(root, shapes=data, output=root / "results")
    result = run_detector_evaluation(p, checkpoint_path=str(root / "mp.pth"), run_id="shapes",
        mode="custom", device="cpu", limit=1, dataset="shapes", top_k=16)
    assert result["artifact_verification"]["rows"] == 1
    subprocess.run([sys.executable, "scripts/eval_detector.py", "--dataset", "shapes",
        "--checkpoint", str(root / "mp.pth"), "--dataset-root", str(data),
        "--output", str(root / "results"), "--workspace", str(root), "--run-id", "shapes_cli",
        "--mode", "custom", "--device", "cpu", "--limit", "1"], check=True, capture_output=True, text=True)
    report = run_performance_evaluation(EvaluationPaths(data), checkpoint_path="../sp.pth",
        image_path="../shapes/a.png", match_image_path="../shapes/a.png",
        output_path=str(root / "perf.json"), device_name="cpu", dtype_name="float32",
        image_hw=(64, 80), warmup=1, repeats=2, top_k=16, nms_size=4, matching_nms_size=8)
    assert report["artifact_verification"]["status"] == "VERIFIED"
    performance = subprocess.run([sys.executable, "scripts/eval_performance.py", "--checkpoint", str(root / "sp.pth"),
        "--image", str(data / "a.png"), "--match-image", str(data / "a.png"),
        "--output", str(root / "perf_cli.json"), "--workspace", str(root),
        "--device", "cpu", "--dtype", "float32", "--size", "64", "80", "--warmup", "1",
        "--repeats", "2", "--top-k", "16", "--print-manifest"], check=True, capture_output=True, text=True)
    assert json.loads(performance.stdout)["manifest"] == json.loads((root / "perf_cli.json.manifest.json").read_text())


def test_performance_formal_settings_and_color_decode(tmp_path):
    color = np.random.default_rng(4).integers(0, 256, (37, 49, 3), dtype=np.uint8)
    path = tmp_path / "color.png"
    assert cv2.imwrite(str(path), color)
    gray, resized = _read_performance_image(path, (64, 80))
    expected = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    np.testing.assert_array_equal(gray, expected)
    np.testing.assert_array_equal(resized, cv2.resize(expected, (80, 64), interpolation=cv2.INTER_LINEAR))
    with pytest.raises(PerformanceEvaluationError, match="formal performance requires"):
        run_performance_evaluation(tmp_path, checkpoint_path=None, image_path=None,
            output_path="unused.json", formal=True)


def test_coco_custom_native_ha_and_boundaries(assets):
    root = assets
    data = root / "coco"
    image(data / "my_image.png")
    # An unselected invalid image must not be decoded or hashed.
    (data / "z_invalid.png").write_bytes(b"invalid")
    p = paths(root, "coco", data)
    result = subprocess.run([sys.executable, "scripts/eval_detector.py", "--dataset", "coco",
        "--checkpoint", str(root / "mp.pth"), "--dataset-root", str(data), "--output", str(root / "results"),
        "--workspace", str(root), "--run-id", "coco", "--mode", "custom", "--device", "cpu", "--limit", "1",
        "--print-manifest"],
        check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["artifact_verification"]["status"] == "VERIFIED"
    concise = subprocess.run([sys.executable, "scripts/eval_detector.py", "--dataset", "coco",
        "--checkpoint", str(root / "mp.pth"), "--dataset-root", str(data), "--output", str(root / "results"),
        "--workspace", str(root), "--run-id", "coco_compact", "--mode", "custom", "--device", "cpu", "--limit", "1"],
        check=True, capture_output=True, text=True)
    concise_payload = json.loads(concise.stdout)
    assert concise_payload["status"] == "COMPLETED"
    assert "metrics" in concise_payload and "result_dir" in concise_payload
    assert "dataset" not in concise_payload
    summary = json.loads((root / "results/detector/coco/summary.json").read_text())
    assert summary["trajectory_pairs"] == 1
    assert summary["artificial_boundary_rows"] > 0


def test_standalone_edge_and_boundary(assets):
    from superpoint_open.evaluation_runners import run_boundary_evaluation
    root = assets
    data = root / "edges"
    image(data / "one.png")
    p = EvaluationPaths(root, output=root / "results")
    edge = run_boundary_evaluation(p, checkpoint_path=str(root / "mp.pth"), run_id="edge",
        device="cpu", dataset="edge", image_root=data, limit=1)
    assert edge["artifact_verification"]["rows"] == 1
    boundary = run_boundary_evaluation(p, checkpoint_path=str(root / "mp.pth"), run_id="boundary",
        device="cpu", dataset="boundary", limit=1, condition="Native")
    assert boundary["artifact_verification"]["rows"] == 3
    for dataset, extra in (("edge", ["--dataset-root", str(data)]), ("boundary", ["--condition", "Native"])):
        subprocess.run([sys.executable, "scripts/eval_detector.py", "--dataset", dataset,
            "--checkpoint", str(root / "mp.pth"), "--output", str(root / "results"),
            "--workspace", str(root), "--run-id", dataset + "_cli", "--mode", "custom",
            "--device", "cpu", "--limit", "1", *extra], check=True, capture_output=True, text=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("condition", ["Native", "HA100", "both"])
def test_standalone_cuda_boundary_enables_fp32_backend(assets, condition, monkeypatch):
    from superpoint_open import evaluation_runners as runners
    root = assets
    paths = EvaluationPaths(root, output=root / "cuda-results")
    original_load = runners._load_eval_model
    expected_tf32 = condition == "Native"

    def checked_load(*args, **kwargs):
        assert torch.backends.cuda.matmul.allow_tf32 is expected_tf32
        assert torch.backends.cudnn.allow_tf32 is expected_tf32
        return original_load(*args, **kwargs)

    monkeypatch.setattr(runners, "_load_eval_model", checked_load)
    initial = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        result = runners.run_boundary_evaluation(paths, checkpoint_path=str(root / "mp.pth"),
            run_id="boundary_" + condition.lower(), device="cuda:0", dataset="boundary",
            limit=1, condition=condition)
        assert result["artifact_verification"]["status"] == "VERIFIED"
        assert torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = initial


def test_paired_comparison_cli(assets):
    root = assets
    hp = root / "hp"
    for sequence, count in (("i_first", 6), ("v_second", 2)):
        directory = hp / sequence
        for i in range(1, count + 1):
            image(directory / f"{i}.ppm", i)
            if i > 1:
                np.savetxt(directory / f"H_1_{i}", np.eye(3))
    p = paths(root, "hpatches", hp)
    for run_id in ("baseline", "candidate"):
        run_hpatches_evaluation(p, checkpoint_path=str(root / "sp.pth"), run_id=run_id,
            mode="custom", device="cpu", limit=6, top_k=8, threshold=0.99, profile="both")
    output = root / "comparison.json"
    subprocess.run([sys.executable, "scripts/compare_evaluation_runs.py", "--domain", "hpatches",
        "--workspace", str(root), "--runs-root", str(root / "results"), "--baseline-run", "baseline",
        "--candidate-run", "candidate", "--output", str(output)], check=True, capture_output=True, text=True)
    result = json.loads(output.read_text())
    assert result["direction"] == "candidate minus baseline"
    assert "exact_3_5" in result["per_k"]["8"]


def test_fixed_fp32_protocol_rejects_half_weights(assets):
    root = assets
    hp = root / "hp"
    image(hp / "i_test/1.ppm")
    image(hp / "i_test/2.ppm")
    np.savetxt(hp / "i_test/H_1_2", np.eye(3))
    model = SuperPoint(channels=(4, 4, 8, 8, 8)).half()
    torch.save(model.state_dict(), root / "half.pth")
    with pytest.raises(ValueError, match="FP32"):
        run_hpatches_evaluation(paths(root, "hpatches", hp), checkpoint_path=str(root / "half.pth"),
            run_id="half", mode="custom", device="cpu", limit=1)


@pytest.mark.parametrize("git_checkout", [False, True])
def test_formal_run_finishes_with_untracked_outputs(tmp_path, git_checkout):
    from superpoint_open.evaluation_runners import _EvaluationRun

    root = tmp_path / "workspace"
    root.mkdir()
    if git_checkout and shutil.which("git") is None:
        pytest.skip("Git is only needed to construct the checkout fixture")
    if git_checkout:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c",
                        "user.email=test@example.invalid", "commit", "--allow-empty", "-qm", "fixture"], check=True)
    p = EvaluationPaths(root, output=root / "eval_output")
    config = {"mode": "formal", "device": "cpu", "protocol_id": "test_edge8"}
    identity = {"family": "natural_edge", "image_id": "a.png"}
    run = _EvaluationRun(p, "detector", "formal_probe", config, {}, {}, expected_rows=[identity])
    assert run.manifest["git"]["repository"] is git_checkout
    if git_checkout:
        assert subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"]).strip()
    result = run.finish([{**identity, "edge8_numerator": 2, "edge8_denominator": 3}], {})
    assert result["artifact_verification"]["rows"] == 1
    with pytest.raises(FileExistsError):
        _EvaluationRun(p, "detector", "formal_probe", config, {}, {}, expected_rows=[identity])


@pytest.mark.parametrize("direct", [False, True])
def test_fixed_coco_trajectory_checks_only_selected_images(tmp_path, monkeypatch, direct):
    from types import SimpleNamespace

    from superpoint_open import coco
    from superpoint_open.evaluation import EvaluationError, sha256_file
    from superpoint_open.evaluation_datasets import coco_trajectory

    root = tmp_path / "coco"
    train = root / "train2014"
    image(train / "present.jpg")
    row = {"image_id": "present", "relative_path": "present.jpg",
           "image_sha256": sha256_file(train / "present.jpg"),
           "eval_homography_json": json.dumps(np.eye(3).tolist()), "eval_homography_f32le_sha256": "fixture"}
    missing = {**row, "image_id": "missing", "relative_path": "missing.jpg"}
    monkeypatch.setattr(coco, "load_coco_stage2_cohorts",
                        lambda *_: SimpleNamespace(trajectory=(row, missing)))
    p = EvaluationPaths(tmp_path, datasets={"coco": train if direct else root})
    rows, identity = coco_trajectory(p, verify_all=True, limit=1)
    assert [r["path"] for r in rows] == [train / "present.jpg"]
    assert identity["pairs"] == 1
    with pytest.raises(EvaluationError, match="missing.jpg"):
        coco_trajectory(p, verify_all=True)
    (train / "present.jpg").write_bytes(b"changed")
    with pytest.raises(EvaluationError, match="SHA mismatch"):
        coco_trajectory(p, verify_all=True, limit=1)


def test_formal_performance_runs_separate_measurements(monkeypatch):
    from superpoint_open import evaluation_runtime as runtime

    calls = []
    model, image0, image1 = object(), object(), object()

    def benchmark(actual_model, image, **options):
        assert actual_model is model and image is image0
        calls.append(options)
        return {"device": "cuda:0", "precision": "torch.float16", "input_hw": [240, 320],
                "environment": {}, "memory": {"peak_allocated_bytes": 100 * len(calls)}}

    monkeypatch.setattr(runtime, "benchmark_feature_pipeline", benchmark)
    result = runtime._benchmark_formal_performance(model, image0, (image0, image1), {}, True)
    assert [call["nms_size"] for call in calls] == [4, 8]
    assert "image_pair" not in calls[0] and calls[1]["image_pair"] == (image0, image1)
    for call in calls:
        assert (call["warmup"], call["repeats"], call["compile_model"]) == (8, 30, True)
    assert result["detector_nms4"]["memory"]["peak_allocated_bytes"] == 100
    assert result["matching_nms8"]["memory"]["peak_allocated_bytes"] == 200


def test_stage3_cli_checks_promotion_before_model_work(tmp_path, monkeypatch, capsys):
    import runpy

    from superpoint_open import download

    script = Path(__file__).resolve().parents[1] / "scripts/generate_pseudo_labels.py"
    args = [str(script), "--stage", "3", "--mode", "generate", "--image-root", "missing",
            "--output", str(tmp_path / "teacher"), "--weights", "missing.pth", "--threshold", ".1",
            "--retain-threshold", ".1"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 2
    assert "requires Linux" in capsys.readouterr().err

    monkeypatch.setattr(sys, "platform", "linux")

    def unsupported(*args):
        raise OSError("filesystem does not support renameat2")

    monkeypatch.setattr(download, "_promote_noreplace", unsupported)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 2
    assert "atomic no-replace directory promotion" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
