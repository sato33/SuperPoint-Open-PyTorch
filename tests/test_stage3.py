import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from superpoint_open.model import MagicPoint, SuperPoint
from superpoint_open.storage import sha256_file, sha256_value
from superpoint_open.training import stage3_training
from superpoint_open.training.checkpoint import load_full_checkpoint
from superpoint_open.training.stage3_data import discover_images, load_coco_stage3_cohorts
from superpoint_open.training.stage3_geometry import mask_keypoints_by_score, render_stage3_pair
from superpoint_open.training.stage3_loss import f010_positive_mask, f010_positive_mask_oracle
from superpoint_open.training.stage3_recipe import resolve_stage3_recipe
from superpoint_open.training.stage3_teacher import FullImageTeacherWriter, evaluate_stage3_quality_gates
from superpoint_open.training.stage3_training import train_superpoint, learning_rate
from superpoint_open.weights import load_weights, save_weights

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_data(tmp_path):
    torch.set_num_threads(1)
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(4)
    for i in range(2):
        cv2.imwrite(str(images / f"image{i}.png"), rng.integers(0, 256, (256, 336, 3), dtype=np.uint8))
    rows = [{k: r[k] for k in ("image_id", "image_sha256", "source_height", "source_width")}
            for r in discover_images(images)]
    torch.manual_seed(5)
    parent = tmp_path / "magicpoint.pth"
    save_weights(MagicPoint(channels=(8, 8, 16, 16, 16)), parent)
    digest = sha256_file(parent)
    labels = tmp_path / "teachers"
    kwargs = dict(image_rows=rows, parent_checkpoint_sha256=digest, generation_threshold=.1,
        generation_receipt_sha256=digest, retain_receipt_sha256=digest,
        pilot_gate_receipt_sha256=digest, source_sha256=digest, config_sha256=digest, seed=0,
        retain_threshold=.2)
    with FullImageTeacherWriter(labels, **kwargs) as writer:
        for row in rows:
            writer.add(dict(image_id=row["image_id"], image_sha256=row["image_sha256"],
                source_hw=(256, 336), points=np.array([[50, 50], [100, 90], [170, 140]], np.float32),
                scores=np.array([.9, .8, .7], np.float32), coverage=np.ones((256, 336), np.uint8)))
        writer.complete()
    return images, labels, parent


def checkpoint(path):
    return load_full_checkpoint(path, expected={})[0]


def test_fixed_cohort_recipe_and_geometry():
    c = load_coco_stage3_cohorts()
    assert (len(c.training), len(c.monitor), len(c.pilot_image_rows())) == (81927, 191, 512)
    from superpoint_open.training.stage3_pipeline import _rows
    rows, fixed = _rows(Path("unused-fixture-root"), False, fixed_cohorts=True)
    assert len(rows) == 82118 and fixed.manifest_sha256 == c.manifest_sha256
    assert {r["image_id"] for r in fixed.training} <= {r["image_id"] for r in rows}
    conf = resolve_stage3_recipe()
    assert [learning_rate(i, conf) for i in (1, 70000, 100000)] == [.0004, .0004, .00004]
    custom = resolve_stage3_recipe(seed=7, batch_size=2, updates=3, workers=0, learning_rate=.001)
    assert custom["profile"] == "custom" and custom["optimizer"]["total_pair_draws"] == 6
    h = torch.tensor([[[1., 0, 0], [0, 1., 0], [0, 0, 1.]],
                      [[1., 0, 7.5], [0, 1., -3.], [0, 0, 1.]]])
    assert torch.equal(f010_positive_mask(h, (3, 4), (3, 4)),
                       f010_positive_mask_oracle(h, (3, 4), (3, 4)))
    p = torch.tensor([[7., 10.], [8., 10.], [9., 10.], [8., 10.]])
    s = torch.tensor([.99, .5, .7, .7])
    _, _, keep, _ = mask_keypoints_by_score(p, s, torch.ones(1, 240, 320), retain_threshold=.5)
    assert keep.tolist() == [2]


def test_training_resume_and_finetune(fixture_data, tmp_path):
    images, labels, parent = fixture_data
    config = resolve_stage3_recipe(seed=7, batch_size=1, updates=3, workers=0, learning_rate=.001)
    common = dict(data_root=images, teachers=labels, config=config, device="cpu")
    alternate = tmp_path / "alternate-magicpoint.pth"
    torch.manual_seed(15)
    save_weights(MagicPoint(channels=(8, 8, 16, 16, 16)), alternate)
    with pytest.raises(ValueError, match="teacher parent checkpoint"):
        train_superpoint(**common, initialize=alternate, output=tmp_path / "wrong-parent")
    assert not (tmp_path / "wrong-parent").exists()
    train_superpoint(**common, initialize=parent, output=tmp_path / "continuous")
    train_superpoint(**common, initialize=parent, output=tmp_path / "paused", stop_after=1)
    assert not (tmp_path / "continuous/resume_link.json").exists()
    assert not (tmp_path / "paused/resume_link.json").exists()
    subprocess.run([sys.executable, str(ROOT / "scripts/train_superpoint.py"), "--resume",
        str(tmp_path / "paused/update-00000001.pt"), "--output", str(tmp_path / "resumed")], check=True)
    link = json.loads((tmp_path / "resumed/resume_link.json").read_text())
    assert link["schema"] == "stage3_resume_link_v1"
    assert link["checkpoint"] == "../paused/update-00000001.pt"
    assert link["sha256"] == sha256_file(tmp_path / "paused/update-00000001.pt")
    assert link["source_sha256"] == checkpoint(tmp_path / "paused/update-00000001.pt")["source_sha256"]
    assert link["update"] == 1
    assert link["parent_resume_link"] is None
    a = checkpoint(tmp_path / "continuous/update-00000003.pt")
    b = checkpoint(tmp_path / "resumed/update-00000003.pt")
    assert a["fixed_coco_cohort"] is False
    assert a["draw_position"] == b["draw_position"]
    assert a["scheduler_state"] == b["scheduler_state"]
    assert a["rng_state"]["python"] == b["rng_state"]["python"]
    assert torch.equal(a["rng_state"]["torch_cpu"], b["rng_state"]["torch_cpu"])
    assert torch.equal(a["data_loader_generator_state"], b["data_loader_generator_state"])
    for key in a["model_state"]:
        assert torch.equal(a["model_state"][key], b["model_state"][key]), key
    for key, state in a["optimizer_state"]["state"].items():
        for field, value in state.items():
            assert torch.equal(value, b["optimizer_state"]["state"][key][field])
    broken = dict(checkpoint(tmp_path / "paused/update-00000001.pt"))
    broken["draw_position"] = dict(broken["draw_position"], next_draw=999)
    torch.save(broken, tmp_path / "broken.pt")
    with pytest.raises(ValueError, match="logical draw"):
        train_superpoint(**common, resume=tmp_path / "broken.pt", output=tmp_path / "broken-run")
    assert not (tmp_path / "broken-run").exists()
    exported = load_weights(tmp_path / "resumed/superpoint.pth", expected_model_type="superpoint")
    assert isinstance(exported, SuperPoint)
    one = resolve_stage3_recipe(seed=9, batch_size=1, updates=1, workers=0)
    train_superpoint(data_root=images, teachers=labels, config=one, device="cpu",
        initialize=tmp_path / "resumed/superpoint.pth", output=tmp_path / "finetune")
    zero = checkpoint(tmp_path / "finetune/update-00000000.pt")
    assert zero["optimizer_state"]["state"] == {}
    assert (tmp_path / "finetune/superpoint.pth").is_file()


def test_resume_link_before_first_save_and_on_write_failure(fixture_data, tmp_path, monkeypatch):
    images, labels, parent = fixture_data
    config = resolve_stage3_recipe(seed=7, batch_size=1, updates=3, workers=0)
    common = dict(data_root=images, teachers=labels, config=config)
    paused = tmp_path / "paused"
    train_superpoint(**common, initialize=parent, output=paused, stop_after=1)
    original = paused / "update-00000001.pt"
    original_digest = sha256_file(original)
    original_source = checkpoint(original)["source_sha256"]
    moved = tmp_path / "nested" / "runs"
    moved.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(moved, target_is_directory=True)
    first = alias / "first"
    second = tmp_path / "second"
    save = stage3_training.save_full_checkpoint
    writes = []

    def check_save(path, payload):
        out = path.parent
        if not any(p.parent == out for p in writes):
            link = json.loads((out / "resume_link.json").read_text())
            assert not path.exists()
            assert not (out / "draws.jsonl").exists()
            assert payload["update"] == link["update"]
            parent_path = (out / link["checkpoint"]).resolve()
            assert not Path(link["checkpoint"]).is_absolute()
            expected_parent = original if out == first else first / "update-00000002.pt"
            assert parent_path == expected_parent.resolve()
            assert link["sha256"] == sha256_file(parent_path)
            assert link["source_sha256"] == checkpoint(parent_path)["source_sha256"]
            assert json.loads((out / "resolved_config.json").read_text())["resume_sha256"] == link["sha256"]
        writes.append(path)
        return save(path, payload)

    monkeypatch.setattr(stage3_training, "save_full_checkpoint", check_save)
    assert train_superpoint(**common, resume=original, output=first, stop_after=2)["status"] == "PAUSED"
    first_link = first / "resume_link.json"
    before = first_link.read_bytes()
    with pytest.raises(FileExistsError):
        train_superpoint(**common, resume=original, output=first)
    assert first_link.read_bytes() == before
    assert train_superpoint(**common, resume=first / "update-00000002.pt", output=second)["status"] == "COMPLETED"
    link = json.loads((second / "resume_link.json").read_text())
    assert (second / link["parent_resume_link"]).resolve() == first_link.resolve()
    assert link["parent_resume_link_sha256"] == sha256_file(first_link)
    assert json.loads(first_link.read_text())["sha256"] == original_digest
    assert json.loads(first_link.read_text())["source_sha256"] == original_source

    write_json = stage3_training.atomic_write_json

    def reject_link(path, value):
        if path.name == "resume_link.json":
            raise OSError("injected link write failure")
        write_json(path, value)

    failed = tmp_path / "failed"
    monkeypatch.setattr(stage3_training, "atomic_write_json", reject_link)
    with pytest.raises(OSError, match="injected link write failure"):
        train_superpoint(**common, resume=original, output=failed)
    assert list(failed.iterdir()) == []


def test_resume_link_uses_digest_of_loaded_checkpoint(fixture_data, tmp_path, monkeypatch):
    images, labels, parent = fixture_data
    config = resolve_stage3_recipe(seed=7, batch_size=1, updates=2, workers=0)
    common = dict(data_root=images, teachers=labels, config=config)
    paused = tmp_path / "paused"
    train_superpoint(**common, initialize=parent, output=paused, stop_after=1)
    original = paused / "update-00000001.pt"
    digest = sha256_file(original)
    load_checkpoint = stage3_training.load_full_checkpoint

    def move_after_loading(path, **kwargs):
        verified = load_checkpoint(path, **kwargs)
        path.rename(paused / "moved.pt")
        return verified

    monkeypatch.setattr(stage3_training, "load_full_checkpoint", move_after_loading)
    resumed = tmp_path / "resumed"
    assert train_superpoint(**common, resume=original, output=resumed)["status"] == "COMPLETED"
    link = json.loads((resumed / "resume_link.json").read_text())
    assert link["sha256"] == digest
    assert (resumed / link["checkpoint"]).resolve() == original
    assert not original.exists()
    assert sha256_file(paused / "moved.pt") == link["sha256"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(("device", "current", "expected"), [
    ("cuda", 0, "cuda:0"),
    ("cuda:0", 0, "cuda:0"),
    ("cuda", 1, "cuda:1"),
    ("cuda:1", 0, "cuda:1"),
    ("cuda:0", 1, "cuda:0"),
])
def test_cuda_training(fixture_data, tmp_path, device, current, expected):
    if max(current, torch.device(expected).index) >= torch.cuda.device_count():
        pytest.skip("a second CUDA device is required")
    images, labels, parent = fixture_data
    config = resolve_stage3_recipe(seed=3, batch_size=1, updates=2, workers=0)
    common = dict(data_root=images, teachers=labels, config=config)
    paused, resumed = tmp_path / "paused", tmp_path / "resumed"
    with torch.cuda.device(current):
        assert train_superpoint(**common, initialize=parent, device=device, output=paused,
                                stop_after=1)["status"] == "PAUSED"
        saved = paused / "update-00000001.pt"
        assert checkpoint(saved)["device"] == expected
        assert train_superpoint(**common, resume=saved, device=expected,
                                output=resumed)["status"] == "COMPLETED"
    assert checkpoint(resumed / "update-00000002.pt")["device"] == expected
    assert load_weights(resumed / "superpoint.pth").descriptor_dim == 256


def test_writer_resume_and_protection(fixture_data, tmp_path):
    images, _, _ = fixture_data
    rows = [{k: r[k] for k in ("image_id", "image_sha256", "source_height", "source_width")}
            for r in discover_images(images)]
    digest = "b" * 64
    args = dict(image_rows=rows, parent_checkpoint_sha256=digest, generation_threshold=.1,
        generation_receipt_sha256=digest, retain_receipt_sha256=digest,
        pilot_gate_receipt_sha256=digest, source_sha256=digest, config_sha256=digest,
        seed=0, retain_threshold=.2)
    def label(row):
        return dict(image_id=row["image_id"], image_sha256=row["image_sha256"], source_hw=(256, 336),
            points=np.array([[50, 50]], np.float32), scores=np.array([.9], np.float32),
            coverage=np.ones((256, 336), np.uint8))
    output = tmp_path / "interrupted"
    with FullImageTeacherWriter(output, **args) as w:
        w.add(label(rows[0]))
    with FullImageTeacherWriter(output, resume=True, **args) as w:
        assert len(w.records) == 1
        w.add(label(rows[1]))
        w.complete()
    with pytest.raises(FileExistsError):
        FullImageTeacherWriter(output, **args)
    with FullImageTeacherWriter(output, resume=True, **args) as w:
        assert w.already_complete


def test_invalid_gate_is_incomplete():
    assert evaluate_stage3_quality_gates({})["status"] == "INCOMPLETE"


def test_custom_teacher_export_and_reload(fixture_data, tmp_path):
    from superpoint_open.training.stage3_pipeline import generate_stage3
    images, _, weights = fixture_data
    destination = tmp_path / "generated"
    result = generate_stage3(image_root=images, output=destination, weights=weights,
        device="cpu", threshold=.005, retain_threshold=.01)
    assert result["images"] == 2 and result["profile"] == "custom"
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["retain_threshold"] == .01
    with np.load(destination / "image0.npz", allow_pickle=False) as label:
        assert label["coverage"].shape == (256, 336)
        assert label["points"].dtype == np.float32
        assert np.all(label["scores"] >= .005)
    assert generate_stage3(image_root=images, output=destination, weights=weights,
        device="cpu", threshold=.005, retain_threshold=.01, resume=True)["images"] == 2


def test_pilot_export_recompute(tmp_path):
    from superpoint_open.training.stage3_pilot import (
        _save_export, _load_export, _cache_direct_measure, _candidate_cache_record)
    from superpoint_open.training.stage3_pipeline import _prepare_teacher
    torch.set_num_threads(1)
    torch.manual_seed(1)
    model = _prepare_teacher(MagicPoint(channels=(8, 8, 16, 16, 16)), torch.device("cpu"))
    image = torch.rand(1, 240, 320)
    config = resolve_stage3_recipe()
    digest = "a" * 64
    _save_export(tmp_path / "cache.npz", model, image, "probe", digest, digest, config, .0001)
    _save_export(tmp_path / "direct.npz", model, image, "probe", digest, digest, config, .005)
    cache = _load_export(tmp_path / "cache.npz", expected_image_id="probe")
    direct = _load_export(tmp_path / "direct.npz", expected_image_id="probe")
    record = _candidate_cache_record(cache)
    assert isinstance(record["candidate_cache_sha256"], str) and record["source_hw"] == (240, 320)
    result = _cache_direct_measure(cache, direct, threshold=.005)
    assert result["points_exact"] and result["scores_exact"]


def test_calibration_and_all_gates():
    from superpoint_open.training.stage3_teacher import (
        calibrate_generation_threshold, calibrate_retain_threshold)
    points = np.array([[30, 30], [70, 70], [100, 100], [150, 150]], np.float32)
    scores = np.array([.1, .2, .3, .4], np.float32)
    caches = [dict(image_id=i, candidates=[(points, scores)], origins=[(0, 0)],
                   source_hw=(240, 320), cache_floor=.0001) for i in ("a", "b")]
    generation = calibrate_generation_threshold(caches, calibration_ids=["a"], comparison_ids=["b"],
        target_mean=4, comparison_target_mean=4, expected_calibration_images=1,
        expected_comparison_images=1, reference_profile_id="custom")
    assert generation["relative_residual"] == 0 and generation["comparison_within_10pct"]
    views = lambda i: [dict(image_id=i, view=v, points=points[:2],
        scores=np.array([.8, .8], np.float32), geometry_valid=np.ones(2, bool),
        valid=np.ones((240, 320), bool)) for v in ("view0", "view1")]
    retain = calibrate_retain_threshold(views("a"), calibration_ids=["a"], comparison_ids=["b"],
        calibration_view_ids=["a"], comparison_view_ids=["b"], target_mean=2, comparison_target_mean=2,
        comparison_views=views("b"), expected_calibration_images=1, expected_comparison_images=1,
        expected_calibration_eligible_images=1, expected_comparison_eligible_images=1,
        reference_profile_id="custom")
    assert retain["best"]["relative_residual"] == 0 and retain["comparison_views"]["within_10pct"]
    digest = "a" * 64
    metrics = {
        "identity": dict.fromkeys(("selection_parent_sha256", "teacher_parent_sha256",
            "initialization_parent_sha256", "candidate_checkpoint_sha256", "expected_candidate_checkpoint_sha256"), digest),
        "parity": dict(cache_to_direct_exact=True, point_arrays_exact=True, score_arrays_exact=True),
        "generation": dict(comparison_manifest_verified=True, comparison_order_verified=True,
            comparison_checkpoint_identity_verified=True, comparison_labels_and_scores_identity=True,
            calibration_relative_residual=0., comparison_relative_residual=0.,
            calibration_images=128, comparison_images=384),
        "retain": dict(calibration_relative_residual=0., comparison_relative_residual=0.,
            comparison_empty_view_rate=0., calibration_views=252, comparison_views=764),
        "homography": dict(reference_r1=.5, candidate_r1=.5, reference_r3=.8, candidate_r3=.8,
            reference_rmse=1., candidate_rmse=1., images=64),
        "seam": dict(reference_0_8_points=100, candidate_0_8_points=100,
            reference_0_8_pixel_area=100., candidate_0_8_pixel_area=100.),
        "black_frame_artifacts": dict(fixture_ids=["black_frame_8", "black_frame_17"],
            all_reference_conditions_present=True, new_isolated_responses=0)}
    metrics["identity"].update(selection_receipt_verified=True, selected_checkpoint_verified=True,
                               candidate_checkpoint_bytes_verified=True)
    gate = evaluate_stage3_quality_gates(metrics)
    assert gate["status"] == "PASS" and len(gate["checks"]) == 13
    import copy
    failures = [
        ("identity", "selection_receipt_verified", False),
        ("parity", "cache_to_direct_exact", False),
        ("generation", "comparison_manifest_verified", False),
        ("generation", "calibration_relative_residual", .021),
        ("generation", "comparison_relative_residual", .101),
        ("retain", "calibration_relative_residual", .021),
        ("retain", "comparison_relative_residual", .101),
        ("retain", "comparison_empty_view_rate", .011),
        ("homography", "candidate_r1", .47),
        ("homography", "candidate_r3", .77),
        ("homography", "candidate_rmse", 1.11),
        ("seam", "candidate_0_8_points", 79),
        ("black_frame_artifacts", "new_isolated_responses", 1),
    ]
    for index, (section, key, value) in enumerate(failures):
        altered = copy.deepcopy(metrics)
        altered[section][key] = value
        result = evaluate_stage3_quality_gates(altered)
        assert result["status"] == "FAIL"
        assert [name for name, passed in result["checks"].items() if not passed] == [gate["gate_ids"][index]]


def test_fixed_coco_cli_calibrate_generate_resume_and_finetune(fixture_data, tmp_path, monkeypatch):
    from superpoint_open.training import stage3_data, stage3_pipeline

    source, _, parent = fixture_data
    images = tmp_path / "train2014"
    images.mkdir()
    pixels = cv2.imread(str(source / "image0.png"))
    for name in ("cal", "compare"):
        assert cv2.imwrite(str(images / f"{name}.jpg"), pixels)
    assert cv2.imwrite(str(images / "too_small.jpg"), pixels[:232, :312])
    rows = {row["image_id"]: row for row in discover_images(images)}

    class FixtureCohorts:
        manifest_sha256 = "b" * 64
        all_rows = (rows["cal"], rows["compare"])
        training = (rows["cal"],)
        monitor = (rows["compare"],)
        reference = {
            "calibration_ids": ["cal", "too_small"],
            "comparison_ids": ["compare"],
            "calibration_retain_view_ids": ["cal"],
            "comparison_retain_view_ids": ["compare"],
            "generation": {"comparison_reference_points_per_image": 120},
        }

        def pilot_image_rows(self):
            return rows

    monkeypatch.setattr(stage3_pipeline, "load_coco_stage3_cohorts", FixtureCohorts)
    monkeypatch.setattr(stage3_data, "load_coco_stage3_cohorts", FixtureCohorts)
    # The narrow synthetic fixture uses feasible density targets.
    monkeypatch.setattr(stage3_pipeline, "GENERATION_TARGET", 120)
    monkeypatch.setattr(stage3_pipeline, "RETAIN_REFERENCE_TARGET_FREEZE", 12.5)
    monkeypatch.setattr(stage3_pipeline, "RETAIN_COMPARISON_REFERENCE_FREEZE", 4.5)

    def cli(script, *args):
        import runpy
        monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")

    calibrate = tmp_path / "calibration"
    teachers = tmp_path / "fixed-teachers"
    common = ("--stage", "3", "--fixed-coco-cohorts", "--image-root", images, "--weights", parent)
    cli("generate_pseudo_labels.py", *common, "--mode", "calibrate", "--output", calibrate)
    receipts = [json.loads((calibrate / name).read_text()) for name in ("generation.json", "retain.json")]
    assert all(r["selection_sha256"] is None and r["profile"] == "custom" for r in receipts)
    assert receipts[0]["calibration_image_count"] == receipts[1]["calibration_image_count"] == 2
    assert receipts[0]["comparison_used_for_threshold_selection"] is False
    assert receipts[1]["calibration_view_count"] == 2
    assert receipts[1]["comparison_views"]["view_count"] == 2

    other = tmp_path / "other-parent.pth"
    save_weights(MagicPoint(channels=(8, 8, 16, 16, 16)), other)
    with pytest.raises(ValueError, match="calibration parent"):
        stage3_pipeline.generate_stage3(image_root=images, output=teachers, weights=other,
                                       calibration=calibrate, fixed_cohorts=True)
    cli("generate_pseudo_labels.py", *common, "--mode", "generate", "--calibration", calibrate,
        "--output", teachers)
    manifest_path = teachers / "manifest.json"
    manifest_text = manifest_path.read_text()
    assert json.loads(manifest_text)["images"] == ["cal", "compare"]
    with pytest.raises(ValueError, match="formal training requires formal teachers"):
        stage3_pipeline.verify_formal_inputs(None, tmp_path, teachers=teachers, image_root=images)

    paused, resumed, finetune = (tmp_path / name for name in ("paused-fixed", "resumed-fixed", "finetune-fixed"))
    training = ("--fixed-coco-cohort", "--data-root", images, "--teachers", teachers,
                "--batch-size", "1", "--workers", "0")
    with pytest.raises(ValueError, match="teacher parent checkpoint"):
        cli("train_superpoint.py", *training, "--initialize", other, "--output", paused, "--updates", 2)
    manifest = json.loads(manifest_text)
    manifest_path.write_text(json.dumps(dict(manifest, complete=False)))
    with pytest.raises(ValueError, match="manifest is not complete"):
        cli("train_superpoint.py", *training, "--initialize", parent, "--output", paused, "--updates", 2)
    manifest_path.write_text(manifest_text)
    with monkeypatch.context() as order_check:
        order_check.setattr(FixtureCohorts, "all_rows", tuple(reversed(FixtureCohorts.all_rows)))
        with pytest.raises(ValueError, match="teacher image order"):
            cli("train_superpoint.py", *training, "--initialize", parent, "--output", paused, "--updates", 2)
    cli("train_superpoint.py", *training, "--initialize", parent, "--output", paused,
        "--updates", 2, "--stop-after", 1)
    cli("train_superpoint.py", "--resume", paused / "update-00000001.pt", "--output", resumed)
    saved = checkpoint(resumed / "update-00000002.pt")
    assert saved["fixed_coco_cohort"] and saved["data_identity"]["sample_count"] == 1
    assert saved["draw_position"]["last_optimizer_batch_sample_ids"] == ["cal"]
    assert {int(v["step"].item()) for v in saved["optimizer_state"]["state"].values()} == {2}
    assert saved["scheduler_state"] == {"completed_updates": 2, "next_lr": None}
    assert isinstance(load_weights(resumed / "superpoint.pth"), SuperPoint)
    cli("train_superpoint.py", *training, "--initialize", resumed / "superpoint.pth",
        "--output", finetune, "--updates", 1)
    initial = checkpoint(finetune / "update-00000000.pt")
    assert initial["initial_weights_model_type"] == "superpoint"
    assert initial["optimizer_state"]["state"] == {}
    assert (finetune / "superpoint.pth").is_file()
