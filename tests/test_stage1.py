import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
import yaml

from superpoint_open import MagicPoint, load_weights, save_weights
from superpoint_open.shapes import (PRIMITIVES, generate_shapes, load_shapes_config,
                                   rasterize_ground_truth, resize_ground_truth, verify_shapes_manifest)
from superpoint_open.training.data import DrawSampler, ShapesDataset, training_loader
from superpoint_open.training.engine import _initialize_weights, resolve_recipe, train_magicpoint
from superpoint_open.training.losses import full_hard_ce_65

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


@pytest.fixture(scope="session")
def shapes(tmp_path_factory):
    target = tmp_path_factory.mktemp("shapes") / "data"
    generate_shapes(target, load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml"), fixture=True)
    return target


@pytest.fixture
def config():
    cfg = resolve_recipe(updates=3, batch_size=2)
    cfg["data"]["sampling"]["workers"] = 0
    cfg["data"]["validation_images"] = 4
    return cfg


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_recipe_and_coordinates():
    formal = resolve_recipe()
    assert formal["profile"] == "formal"
    assert formal["optimizer"]["updates"] == 50000
    assert formal["data"]["sampling"]["workers"] == 10
    assert resolve_recipe(seed=1)["profile"] == "custom"
    assert resolve_recipe(learning_rate=0.002)["profile"] == "custom"
    assert resolve_recipe(batch_size=2)["profile"] == "custom"
    assert resolve_recipe(workers=0)["data"]["sampling"]["workers"] == 0
    with pytest.raises(ValueError):
        resolve_recipe(updates=0)
    a = np.array([[2., 4.], [0., 0.]], dtype=np.float32)
    np.testing.assert_array_equal(resize_ground_truth(a, (8, 4), (4, 4)),
                                  np.array([[2., 1.75], [0., -.25]], dtype=np.float32))
    stats = rasterize_ground_truth(np.array([[.5, .5], [0., 0.], [1.5, 1.5], [7.01, 0.]]), (8, 8))
    assert stats["unique_raster_pixels"] == 2
    assert stats["out_of_frame_gt_count"] == 1
    assert stats["cell_collision_extra_points"] == 2
    for name in ("magicpoint_shapes_half_pixel.yaml", "shapes_half_pixel.yaml", "data_sources.yaml"):
        assert (ROOT / "configs" / name).read_bytes() == (ROOT / "src/superpoint_open/recipes" / name).read_bytes()


def test_shapes_integrity_and_protection(shapes, tmp_path):
    manifest = verify_shapes_manifest(shapes)
    assert manifest["counts"] == dict(training=9, validation=9, test=9)
    assert {r["primitive"] for r in manifest["files"]} == set(PRIMITIVES)
    with pytest.raises(FileExistsError):
        generate_shapes(shapes, load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml"), fixture=True)
    copy_root = tmp_path / "copy"
    shutil.copytree(shapes, copy_root)
    image = copy_root / manifest["files"][0]["image"]
    image.write_bytes(image.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        verify_shapes_manifest(copy_root)


def test_shapes_manifest_paths_use_posix_form_even_for_windows_style_paths():
    from pathlib import PureWindowsPath
    import superpoint_open.shapes as shapes_module

    image = "training/draw_multiple_polygons/000007.png"
    expected = "training/draw_multiple_polygons/000007.npz"
    # A Windows path implementation would stringify the corresponding path with
    # backslashes. Manifest path derivation must remain POSIX on every host.
    assert str(PureWindowsPath(image).with_suffix(".npz")) != expected
    assert shapes_module._shape_label_relative_path(image) == expected


def test_shapes_parallel_generation_is_byte_identical(tmp_path):
    config = load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml")
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    assert generate_shapes(serial, config, fixture=True, workers=1)["workers"] == 1
    assert generate_shapes(parallel, config, fixture=True, workers=2)["workers"] == 2
    serial_files = sorted(path.relative_to(serial) for path in serial.rglob("*") if path.is_file())
    parallel_files = sorted(path.relative_to(parallel) for path in parallel.rglob("*") if path.is_file())
    assert serial_files == parallel_files
    for relative in serial_files:
        if relative.name == "manifest.json":
            continue
        assert (serial / relative).read_bytes() == (parallel / relative).read_bytes()
    serial_manifest = verify_shapes_manifest(serial)
    parallel_manifest = verify_shapes_manifest(parallel)
    serial_manifest.pop("created_at_utc")
    parallel_manifest.pop("created_at_utc")
    assert serial_manifest == parallel_manifest
    assert [row["sample_seed"] for row in serial_manifest["files"]] == [
        row["sample_seed"] for row in parallel_manifest["files"]]


def test_concurrent_serial_shapes_generations_keep_outputs_and_settings_isolated(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    config = load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml")
    first, second = tmp_path / "first", tmp_path / "second"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(generate_shapes, target, config, fixture=True, workers=1)
                   for target in (first, second)]
        results = [future.result() for future in futures]
    assert [result["path"] for result in results] == [str(first), str(second)]
    assert verify_shapes_manifest(first)["counts"] == {"training": 9, "validation": 9, "test": 9}
    assert verify_shapes_manifest(second)["counts"] == {"training": 9, "validation": 9, "test": 9}
    for split in ("training", "validation", "test"):
        left = json.loads((first / "manifest.json").read_text())["splits"][split]
        right = json.loads((second / "manifest.json").read_text())["splits"][split]
        assert left == right


def test_concurrent_sample_calls_keep_seed_and_config_rng_independent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import copy
    import superpoint_open.shapes as shapes_module

    config_a = load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml")
    config_b = copy.deepcopy(config_a)
    config_b["seed"] = 17
    config_b["blur"]["sigma"] = float(config_b["blur"]["sigma"]) + 1.0
    job_a = (0, "draw_lines", 0, "training", 0, 12345)
    job_b = (1, "draw_polygon", 0, "training", 0, 54321)

    expected_a, expected_b = tmp_path / "expected-a", tmp_path / "expected-b"
    expected_a.mkdir()
    expected_b.mkdir()
    shapes_module._generate_shapes_sample(job_a, config_a, expected_a)
    shapes_module._generate_shapes_sample(job_b, config_b, expected_b)

    actual_a, actual_b = tmp_path / "actual-a", tmp_path / "actual-b"
    actual_a.mkdir()
    actual_b.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(shapes_module._generate_shapes_sample, job_a, config_a, actual_a),
                   pool.submit(shapes_module._generate_shapes_sample, job_b, config_b, actual_b)]
        [future.result() for future in futures]
    for stage in ((expected_a, actual_a), (expected_b, actual_b)):
        expected, actual = stage
        for relative in ("training/draw_lines/000000.png", "training/draw_lines/000000.npz",
                         "training/draw_polygon/000000.png", "training/draw_polygon/000000.npz"):
            expected_file, actual_file = expected / relative, actual / relative
            if expected_file.exists():
                assert actual_file.read_bytes() == expected_file.read_bytes()


def test_concurrent_serial_failure_does_not_damage_other_generation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import superpoint_open.shapes as shapes_module

    config = load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml")
    real_generate = shapes_module._generate_shapes_sample
    failed_stage_prefix = ".fails.staging-"

    def fail_only_first_output(job, config_arg=None, stage_arg=None):
        if stage_arg is not None and stage_arg.name.startswith(failed_stage_prefix):
            raise RuntimeError("injected serial generation failure")
        return real_generate(job, config_arg, stage_arg)

    monkeypatch.setattr(shapes_module, "_generate_shapes_sample", fail_only_first_output)
    with ThreadPoolExecutor(max_workers=2) as pool:
        bad = pool.submit(generate_shapes, tmp_path / "fails", config, fixture=True, workers=1)
        good = pool.submit(generate_shapes, tmp_path / "succeeds", config, fixture=True, workers=1)
        with pytest.raises(RuntimeError, match="injected"):
            bad.result()
        good.result()
    assert not (tmp_path / "fails").exists()
    assert verify_shapes_manifest(tmp_path / "succeeds")["complete"] is True
    failed_stages = list(tmp_path.glob(".fails.staging-*"))
    assert len(failed_stages) == 1
    assert json.loads((failed_stages[0] / "manifest.json").read_text())["status"] == "FAILED_INCOMPLETE"


def test_shapes_worker_count_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        generate_shapes(tmp_path / "bad", load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml"),
                        fixture=True, workers=0)


def test_default_shapes_workers_leaves_capacity_and_caps_at_eight(monkeypatch):
    import superpoint_open.shapes as shapes_module

    monkeypatch.setattr(shapes_module.os, "sched_getaffinity",
                        lambda _pid: set(range(12)), raising=False)
    assert shapes_module.default_shapes_workers() == 8
    monkeypatch.setattr(shapes_module.os, "sched_getaffinity",
                        lambda _pid: set(range(3)), raising=False)
    assert shapes_module.default_shapes_workers() == 2
    monkeypatch.setattr(shapes_module.os, "sched_getaffinity",
                        lambda _pid: set(range(1)), raising=False)
    assert shapes_module.default_shapes_workers() == 1


def test_shapes_worker_failure_leaves_incomplete_staging_data(tmp_path, monkeypatch):
    import superpoint_open.shapes as shapes_module

    monkeypatch.setattr(shapes_module, "_shape_jobs", lambda *_args: iter([(0,)]))
    target = tmp_path / "failed"
    with pytest.raises(ValueError):
        generate_shapes(target, load_shapes_config(ROOT / "configs/shapes_half_pixel.yaml"),
                        fixture=True, workers=2)
    assert not target.exists()
    staging = list(tmp_path.glob(".failed.staging-*"))
    assert len(staging) == 1
    manifest = json.loads((staging[0] / "manifest.json").read_text())
    assert manifest["status"] == "FAILED_INCOMPLETE"
    assert manifest["complete"] is False


def test_draw_sampling_and_spawn(shapes, config):
    data = ShapesDataset(shapes, "training", seed=12, augmentation=config["data"]["augmentation"])
    sampler = list(DrawSampler(len(data), 2, 2, 4, 12))
    assert [d for _, d in sampler] == [4, 5, 6, 7]
    options = dict(batch_size=2, stop_step=2, seed=12, workers=1, prefetch_factor=2,
                   persistent_workers=False, pin_memory=False)
    loader, _ = training_loader(data, start_step=0, **options)
    batches = list(loader)
    restart, _ = training_loader(data, start_step=1, **options)
    tail = list(restart)[0]
    for key in ("image", "keypoint_map", "valid_mask", "geometric_valid_mask", "draw"):
        assert torch.equal(batches[1][key], tail[key])
    assert batches[1]["sample_id"] == tail["sample_id"]


def test_training_resume_and_weights(shapes, config, tmp_path):
    def run(name, **kwargs):
        return train_magicpoint(data_root=shapes, output=tmp_path / name, config=config, **kwargs)
    full = run("full")
    paused = run("paused", stop_after=1)
    assert paused["status"] == "PAUSED"
    run("resumed", resume=tmp_path / "paused/update-00000001.pt")
    a = checkpoint(tmp_path / "full" / full["checkpoint"])
    b = checkpoint(tmp_path / "resumed/update-00000003.pt")
    for key in ("model_state", "optimizer_state", "rng_state", "data_loader_generator_state",
                "draw_position", "loss_window", "validation_loss"):
        assert_tree_equal(a[key], b[key])
    loaded = load_weights(tmp_path / "resumed/magicpoint.pth", expected_model_type="magicpoint")
    assert_tree_equal(loaded.state_dict(), b["model_state"])
    custom = copy.deepcopy(config)
    custom["optimizer"]["updates"] = 1
    result = train_magicpoint(data_root=shapes, output=tmp_path / "initialized", config=custom,
                              initialize=tmp_path / "resumed/magicpoint.pth")
    assert not result["formal_recipe"]
    initial = checkpoint(tmp_path / "initialized/update-00000000.pt")
    assert initial["optimizer_state"]["state"] == {}
    assert_tree_equal(initial["model_state"], b["model_state"])
    with pytest.raises(ValueError, match="configuration differs"):
        changed = copy.deepcopy(config)
        changed["seed"] += 1
        train_magicpoint(data_root=shapes, output=tmp_path / "bad", config=changed,
                         resume=tmp_path / "paused/update-00000001.pt")
    with pytest.raises(FileExistsError):
        run("full")
    with pytest.raises(ValueError):
        run("bad2", initialize=tmp_path / "resumed/magicpoint.pth",
            resume=tmp_path / "paused/update-00000001.pt")


def test_initial_weights_allow_fp16(tmp_path):
    original = MagicPoint().half()
    save_weights(original, tmp_path / "half.pth")
    model = MagicPoint()
    _initialize_weights(model, tmp_path / "half.pth")
    for key, value in model.state_dict().items():
        assert torch.equal(value, original.state_dict()[key].to(value.dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_training(shapes, config, tmp_path):
    config["optimizer"]["updates"] = 2
    result = train_magicpoint(data_root=shapes, output=tmp_path / "cuda", config=config, device="cuda", deterministic=True)
    assert result["updates"] == 2
    assert isinstance(load_weights(tmp_path / "cuda/magicpoint.pth"), MagicPoint)
    train_magicpoint(data_root=shapes, output=tmp_path / "cuda-paused", config=config,
                     device="cuda", stop_after=1, deterministic=True)
    train_magicpoint(data_root=shapes, output=tmp_path / "cuda-resumed", config=config, device="cuda", deterministic=True,
                     resume=tmp_path / "cuda-paused/update-00000001.pt")
    full = checkpoint(tmp_path / "cuda/update-00000002.pt")
    resumed = checkpoint(tmp_path / "cuda-resumed/update-00000002.pt")
    for key in ("model_state", "optimizer_state", "rng_state", "draw_position"):
        assert_tree_equal(full[key], resumed[key])


@pytest.mark.skipif(not os.environ.get("SUPERPOINT_STAGE1_REFERENCE"), reason="Reference package not supplied")
def test_private_stage1_oracle(shapes, config, tmp_path):
    reference = Path(os.environ["SUPERPOINT_STAGE1_REFERENCE"]).resolve()
    (tmp_path / "configs").mkdir()
    shutil.copyfile(ROOT / "configs/shapes_half_pixel.yaml", tmp_path / "configs/shapes_half_pixel.yaml")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='oracle'\n")
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = dict(os.environ, PYTHONPATH=str(reference.parent), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(ROOT / "tests/reference_stage1_oracle.py"), str(tmp_path)],
                   env=env, check=True)
    ref = tmp_path / "data/synthetic_shapes/fixtures/phase19c3_cpu_v1"
    a, b = verify_shapes_manifest(shapes), verify_shapes_manifest(ref)
    assert a["splits"] == b["splits"]
    for row in a["files"]:
        image, label = row["image"], row["gt"]
        np.testing.assert_array_equal(cv2.imread(str(shapes / image), 0), cv2.imread(str(ref / image), 0))
        with np.load(shapes / label) as left, np.load(ref / label) as right:
            np.testing.assert_array_equal(left["points"], right["points"])
    probe = checkpoint(tmp_path / "probe.pt")
    sample = ShapesDataset(shapes, "training", seed=config["seed"],
                           augmentation=config["data"]["augmentation"])[(0, 23)]
    assert_tree_equal(sample, probe["sample"])
    torch.manual_seed(51)
    logits = torch.randn(2, 65, 2, 3, requires_grad=True)
    labels = torch.zeros(2, 16, 24)
    labels[:, 1, 1] = labels[:, 6, 6] = 1
    mask = torch.ones_like(labels)
    mask[1, :8, :8] = 0
    loss = full_hard_ce_65(logits, labels, mask)
    loss.backward()
    assert_tree_equal(loss.detach(), probe["loss"])
    assert_tree_equal(logits.grad, probe["gradient"])
    assert_tree_equal(torch.get_rng_state(), probe["rng"])
    train_magicpoint(data_root=shapes, output=tmp_path / "public-run", config=config)
    ours = checkpoint(tmp_path / "public-run/update-00000003.pt")
    theirs = checkpoint(tmp_path / "private-run/checkpoints/update-00000003.pt")
    for key in ("model_state", "optimizer_state", "rng_state", "data_loader_generator_state",
                "draw_position", "validation_loss", "loss_window", "initial_state_sha256"):
        assert_tree_equal(ours[key], theirs[key])
