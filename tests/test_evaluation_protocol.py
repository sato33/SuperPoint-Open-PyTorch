import numpy as np
import pytest
import torch

from superpoint_open.evaluation import (
    estimate_pose_v3,
    mutual_nearest_matches,
    official_pose_auc,
    resize_intrinsics_colmap,
    resize_intrinsics_scannet,
    sample_hpatches_legacy_descriptors,
    paired_pose_auc_bootstrap,
)
from superpoint_open.inference import sample_descriptors_at_points
from superpoint_open.evaluation_runtime import (benchmark_feature_pipeline,
    run_performance_evaluation, verify_performance_artifact, PerformanceEvaluationError)
from superpoint_open.model import SuperPoint
from superpoint_open.training import stage2_evaluation
from superpoint_open.paths import RepositoryPaths
from superpoint_open.evaluation import EvaluationError
from superpoint_open.evaluation_runners import (
    _EvaluationRun, _bootstrap_hpatches_metric, verify_evaluation_run,
)


def test_hpatches_sampler_is_separate_from_pose_center_sampler():
    raw = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 4, 4) + 1
    points = torch.tensor([[11.0, 13.0], [17.0, 19.0]])
    hpatches = sample_hpatches_legacy_descriptors(raw, points)
    pose, valid = sample_descriptors_at_points(raw, points, (32, 32))
    assert valid.tolist() == [True, True]
    assert hpatches.shape == pose.shape == (2, 2)
    assert torch.allclose(hpatches.norm(dim=1), torch.ones(2), atol=1e-6)
    assert torch.allclose(pose.norm(dim=1), torch.ones(2), atol=1e-6)
    assert not torch.allclose(hpatches, pose, atol=1e-6)


def test_mnn_and_pose_auc_keep_frozen_denominators():
    first = np.eye(3, dtype=np.float32)
    second = first[[1, 0, 2]]
    matches, distances = mutual_nearest_matches(first, second)
    assert matches.tolist() == [[0, 1], [1, 0], [2, 2]]
    assert np.allclose(distances, 0)
    assert official_pose_auc([0.0, float("inf")]) == {5: 0.5, 10: 0.5, 20: 0.5}


def test_dataset_camera_resize_conventions_are_distinct():
    camera = np.array([[100.0, 0, 50], [0, 120, 40], [0, 0, 1]])
    colmap = resize_intrinsics_colmap(camera, (0.5, 0.25))
    scannet = resize_intrinsics_scannet(camera, (50, 20), (100, 80))
    assert np.array_equal(colmap, np.array([[50, 0, 25], [0, 30, 10], [0, 0, 1.0]]))
    assert np.allclose(scannet, np.array([[50, 0, 24.75], [0, 30, 9.625], [0, 0, 1.0]]))


def test_pose_v3_known_camera_translation_cpu():
    rng = np.random.default_rng(71)
    points3d = np.column_stack((rng.uniform(-1, 1, 80), rng.uniform(-0.7, 0.7, 80),
                                rng.uniform(3, 8, 80)))
    translation = np.array([0.25, 0.01, 0.0])
    camera = {"K": np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]),
              "dist": np.zeros(4)}
    points0 = points3d[:, :2] / points3d[:, 2:3]
    moved = points3d + translation
    points1 = moved[:, :2] / moved[:, 2:3]
    pixel0 = np.column_stack((500 * points0[:, 0] + 320, 500 * points0[:, 1] + 240))
    pixel1 = np.column_stack((500 * points1[:, 0] + 320, 500 * points1[:, 1] + 240))
    result = estimate_pose_v3(pixel0, pixel1, camera, camera, np.eye(3), translation,
                              seed=1739, convention="integer_pixel_center")
    assert result["protocol_id"] == "pose_depth_exact_pixel_center_v3_20261122"
    assert result["pose_success"] is True
    assert result["pose_auc_success"] is True
    assert result["rotation_error_deg"] < 0.1
    assert result["translation_error_deg"] < 0.1


def test_performance_fixture_reports_separate_cpu_stages_without_cuda():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = SuperPoint(channels=(4, 4, 8, 8, 8)).cpu().eval()
    image = torch.linspace(0, 1, 64 * 80).reshape(1, 1, 64, 80)
    report = benchmark_feature_pipeline(model, image, warmup=0, repeats=1)
    assert report["schema"] == "superpoint_performance_measurement_v2"
    assert report["model_identity"]["kind"] == "unregistered_fixture_model"
    assert report["timing_methods"]["model_forward"] == "cpu_wall_clock"
    assert report["timing_methods"]["nms"] == "cpu_wall_clock"
    assert set(report["measurements"]) == {
        "model_forward", "nms", "sparse_descriptor_sampling", "feature_extraction",
        "matching", "matching_inclusive_pair"}
    assert report["measurements"]["matching"] is None
    assert report["memory"] == {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    assert report["compile_profile"]["status"] == "NOT_REQUESTED"


def test_performance_fixture_measures_matching_inclusive_pair_cpu():
    torch.set_num_threads(1)
    model = SuperPoint(channels=(4, 4, 8, 8, 8)).cpu().eval()
    image0 = torch.linspace(0, 1, 64 * 80).reshape(1, 1, 64, 80)
    image1 = torch.flip(image0, (-1,))
    report = benchmark_feature_pipeline(model, image0, image_pair=(image0, image1),
                                        warmup=0, repeats=1, top_k=32)
    assert report["timing_methods"]["matching"] == "cpu_wall_clock"
    assert report["timing_methods"]["matching_inclusive_pair"] == "cpu_wall_clock"
    assert report["measurements"]["matching"]["mean_ms"] >= 0
    assert report["measurements"]["matching_inclusive_pair"]["mean_ms"] >= 0
    assert len(report["result_identity"]["matching_input_keypoint_counts"]) == 2
    assert report["result_identity"]["mnn_match_count"] >= 0
    assert report["torch_compile"] is False


def test_performance_compile_profile_separates_first_call_and_steady_state(monkeypatch):
    torch.set_num_threads(1)
    model = SuperPoint(channels=(4, 4, 8, 8, 8)).cpu().eval()
    image = torch.linspace(0, 1, 64 * 80).reshape(1, 1, 64, 80)
    monkeypatch.setattr(torch, "compile", lambda module: module)
    report = benchmark_feature_pipeline(model, image, warmup=0, repeats=1,
        compile_model=True)
    profile = report["compile_profile"]
    assert report["torch_compile"] is True
    assert profile["status"] == "MEASURED"
    assert profile["first_call_wall_ms"] >= 0
    assert profile["first_call_scope"] == "torch.compile first invocation plus first forward"
    assert profile["steady_state_model_forward"]["mean_ms"] >= 0


def test_evaluation_run_completion_manifest_reopens_and_detects_tampering(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
    paths = RepositoryPaths(tmp_path)
    run = _EvaluationRun(paths, "fixture", "run1",
        {"mode": "fixture", "protocol_id": "fixture_protocol", "device": "cpu"},
        {"sha256": "a" * 64}, {"dataset_id": "fixture", "pairs": 1},
        expected_rows=[{"pair_id": 0}])
    result = run.finish([{"pair_id": 0, "metric": 1.0}], {"pairs": 1})
    assert result["artifact_verification"]["status"] == "VERIFIED"
    reopened = verify_evaluation_run(paths, domain="fixture", run_id="run1")
    assert reopened["fixture_only"] is True
    assert reopened["rows"] == 1
    rows_path = paths.root / "runs/evaluations/fixture/run1/per_image_or_pair.jsonl"
    rows_path.write_text('{"pair_id":0,"metric":0.0}\n', encoding="utf-8")
    with pytest.raises(EvaluationError, match="missing or changed"):
        verify_evaluation_run(paths, domain="fixture", run_id="run1")


def test_evaluation_run_verifier_rejects_interrupted_run(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
    paths = RepositoryPaths(tmp_path)
    _EvaluationRun(paths, "fixture", "interrupted",
        {"mode": "fixture", "protocol_id": "fixture_protocol", "device": "cpu"},
        {"sha256": "a" * 64}, {"dataset_id": "fixture", "pairs": 0}, expected_rows=[])
    with pytest.raises(EvaluationError, match="completion manifest is missing"):
        verify_evaluation_run(paths, domain="fixture", run_id="interrupted")


def test_performance_cli_artifact_manifest_verifies_output_and_rejects_tampering(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
    paths = RepositoryPaths(tmp_path)
    result = run_performance_evaluation(paths, checkpoint_path=None, image_path=None,
        output_path="runs/evaluations/performance/fixture.json", fixture=True,
        device_name="cpu", dtype_name="float32", warmup=0, repeats=1, top_k=32)
    assert result["artifact_verification"]["status"] == "VERIFIED"
    reopened = verify_performance_artifact(paths, "runs/evaluations/performance/fixture.json")
    assert reopened["fixture_only"] is True
    path = tmp_path / "runs/evaluations/performance/fixture.json"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(PerformanceEvaluationError, match="identity or output SHA"):
        verify_performance_artifact(paths, "runs/evaluations/performance/fixture.json")


def test_frozen_paired_bootstraps_use_cluster_identity_seed_and_direction():
    a = [
        {"sequence": "i_aa", "image": image, "value": value}
        for image, value in ((2, 0.1), (3, None), (4, 0.4))
    ] + [
        {"sequence": "v_bb", "image": image, "value": value}
        for image, value in ((2, 0.2), (3, 0.3), (4, 0.5))
    ]
    b = [dict(row, value=(None if row["value"] is None else row["value"] + 0.1)) for row in a]
    actual = _bootstrap_hpatches_metric(a, b, key="value", replicates=200, seed=0)
    sequences = sorted({row["sequence"] for row in a})
    by_sequence = lambda rows: [
        [row["value"] for row in rows if row["sequence"] == sequence and row["value"] is not None]
        for sequence in sequences
    ]
    values_a, values_b = by_sequence(a), by_sequence(b)
    sums_a = np.asarray([sum(values) for values in values_a])
    sums_b = np.asarray([sum(values) for values in values_b])
    counts_a = np.asarray([len(values) for values in values_a])
    counts_b = np.asarray([len(values) for values in values_b])
    rng = np.random.default_rng(0)
    expected = []
    for _ in range(200):
        selected = rng.integers(0, len(sequences), len(sequences))
        expected.append(sums_b[selected].sum() / counts_b[selected].sum()
                        - sums_a[selected].sum() / counts_a[selected].sum())
    assert actual["estimate_b_minus_a"] == pytest.approx(0.1)
    assert actual["low_95"] == pytest.approx(np.quantile(expected, 0.025))
    assert actual["high_95"] == pytest.approx(np.quantile(expected, 0.975))
    errors_a = {0: 1.0, 1: 8.0, 2: 2.0, 3: 12.0}
    errors_b = {0: 2.0, 1: 9.0, 2: 3.0, 3: 15.0}
    clusters = {0: "scene_a", 1: "scene_a", 2: "scene_b", 3: "scene_b"}
    pose = paired_pose_auc_bootstrap(errors_a, errors_b, clusters, replicates=200, seed=0)
    assert pose["unit"] == "caller-provided frozen groups"
    assert pose["groups"] == 2 and pose["pairs"] == 4
    assert pose["replicates"] == 200 and pose["seed"] == 0
    for threshold in ("5", "10", "20"):
        row = pose["auc_delta"][threshold]
        assert row["estimate"] == pytest.approx(row["model_a"] - row["model_b"])


def test_evaluation_v2_rejects_rehashed_equal_length_wrong_pair(tmp_path):
    import json
    from hashlib import sha256

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
    paths = RepositoryPaths(tmp_path)
    run = _EvaluationRun(paths, "fixture", "substitution",
        {"mode": "fixture", "protocol_id": "test", "device": "cpu"}, {}, {},
        expected_rows=[{"pair_id": 0}, {"pair_id": 1}])
    run.finish([{"pair_id": 0}, {"pair_id": 1}], {})
    root = tmp_path / "runs/evaluations/fixture/substitution"
    wrong_rows = b'{"pair_id":0}\n{"pair_id":0}\n'
    (root / "per_image_or_pair.jsonl").write_bytes(wrong_rows)
    completion = root / "completion.json"
    payload = json.loads(completion.read_text())
    payload["outputs"]["per_image_or_pair.jsonl"]["sha256"] = sha256(wrong_rows).hexdigest()
    completion.write_text(json.dumps(payload))
    with pytest.raises(EvaluationError, match="ordered input IDs"):
        verify_evaluation_run(paths, domain="fixture", run_id="substitution")


def test_shapes_cardinality_first_even_when_greedy_would_drop_a_match():
    from superpoint_open.evaluation_runners import _shape_point_metrics
    # The nearest local pair (0, 1) leaves only an out-of-radius partner.
    truth = np.array([[1, 0], [-2, 0], [1.1, 0]])
    points = np.array([[0, 0], [3, 0]])
    metric = _shape_point_metrics(points, truth)
    assert metric["ground_truth"] == metric["true_positive"] == 2
    assert metric["localization_error_rmse_px"] == 2
    assert _shape_point_metrics(points, np.empty((0, 2)))["true_positive"] == 0


def test_hpatches_multik_prefix_precedes_visibility():
    from superpoint_open.evaluation_runners import _repeatability_hp
    first = np.array([[9., 0.], [1., 0.]])
    second = np.array([[3., 0.]])
    transform = np.array([[1., 0., 2.], [0., 1., 0.], [0., 0., 1.]])
    legacy = _repeatability_hp(first, second, transform, (10, 10), 1)
    pure_k = _repeatability_hp(first, second, transform, (10, 10), 1, prefix_first=True)
    assert legacy["repeatability"] == 1
    assert pure_k["repeatability"] == 0


def test_fixed_hpatches_nms8_keeps_selected_invisible_target_as_nn_candidate(monkeypatch):
    import superpoint_open.evaluation_runners as runners

    pair = {"pair_id": "319", "sequence": "v_bark", "alteration": "v", "image": 6,
            "image0": "v_bark/1", "image1": "v_bark/6",
            "image0_sha256": "a" * 64, "image1_sha256": "b" * 64, "gt_sha256": "c" * 64}
    first = {"keypoints": np.asarray([[0.0, 5.0]]),
             "descriptors": np.asarray([[1.0, 0.0]], dtype=np.float32)}
    second = {"keypoints": np.asarray([[0.0, 5.0], [8.0, 5.0]]),
              "descriptors": np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)}
    transform = np.asarray([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    original = runners._repeatability_hp

    monkeypatch.setattr(runners, "_repeatability_hp",
        lambda *args, **kwargs: original(*args, **{**kwargs, "prefix_first": False}))
    old_row, _ = runners._hpatches_pair_metric(
        pair, first, second, transform, top_k=2, mode="fixed", repeatability_k=2,
        repeatability_hw=(10, 10))
    monkeypatch.setattr(runners, "_repeatability_hp", original)
    fixed_row, _ = runners._hpatches_pair_metric(
        pair, first, second, transform, top_k=2, mode="fixed", repeatability_k=2,
        repeatability_hw=(10, 10))

    assert old_row["eligible_queries"] == fixed_row["eligible_queries"] == 2
    assert old_row["repeated_queries"] == 0
    assert fixed_row["repeated_queries"] == 1
    assert fixed_row["repeatability"] == 0.5
    assert fixed_row["localization_error"] == 2.0
    unchanged = ("mnn_count", "correct_mnn_1", "correct_mnn_3", "correct_mnn_5",
                 "precision_1", "precision_3", "precision_5", "matching_score_1",
                 "matching_score_3", "matching_score_5", "estimation_failed", "inliers",
                 "failure_reason", "correct_1", "correct_3", "correct_5", "ransac_seed")
    assert {key: old_row[key] for key in unchanged} == {key: fixed_row[key] for key in unchanged}


def test_hpatches_nms4_detector_and_half_open_visibility_contract():
    from superpoint_open.evaluation_runners import _repeatability_hp

    identity = np.eye(3)
    detector0 = np.asarray([[9.999, 5.0], [10.0, 5.0]])
    detector1 = np.asarray([[9.999, 5.0], [10.0, 5.0]])
    nms4 = _repeatability_hp(
        detector0, detector1, identity, (10, 10), 2, prefix_first=True)
    assert nms4["repeatability_points0"] == 1
    assert nms4["repeatability_points1"] == 1
    assert nms4["eligible_queries"] == 2
    assert nms4["repeated_queries"] == 2
    assert nms4["localization_error"] == 0.0


def test_hpatches_repeatability_handles_one_sided_empty_features():
    from superpoint_open.evaluation_runners import _repeatability_hp

    result = _repeatability_hp(
        np.empty((0, 2)), np.asarray([[2.0, 3.0]]), np.eye(3),
        (10, 10), 1, prefix_first=True)
    assert result["repeatability_points0"] == 0
    assert result["repeatability_points1"] == 1
    assert result["eligible_queries"] == 1
    assert result["repeated_queries"] == 0
    assert result["repeatability"] == 0.0
    assert result["localization_error"] is None


def test_coco_detector_manifest_counts_clean_and_warped_calibration_views(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from superpoint_open import coco, evaluation_runners as runners
    from superpoint_open.training import stage2_backend
    from superpoint_open.model import MagicPoint

    class ManifestCaptured(Exception):
        pass

    def capture(_paths, _domain, _run_id, _config, _checkpoint, dataset, **_kwargs):
        assert dataset["validation_pair_count"] == 256
        assert dataset["calibration_image_count"] == 256
        assert dataset["calibration_view_count"] == 512
        assert _config["countmatched_targets"] == [100, 200, 500]
        assert _config["fixed_point_counts"] == [50, 100, 200, 300, 500, 1000]
        assert _config["native_nms_size"] == _config["ha_nms_size"] == 4
        assert _config["ha_observations"] == 100
        assert _config["artificial_mask_inference_filter"] is False
        raise ManifestCaptured

    monkeypatch.setattr(runners, "_load_eval_model", lambda *_a, **_kw: (MagicPoint(), {}))
    monkeypatch.setattr(stage2_backend, "configure_stage2_backend",
                        lambda device: (torch.device("cpu"), {"device": device}))
    monkeypatch.setattr(runners, "coco_trajectory", lambda *_a, **_kw: ([], {}))
    monkeypatch.setattr(coco, "load_coco_stage2_cohorts",
                        lambda _paths: SimpleNamespace(validation=[{}] * 256, manifest_sha256="fixture"))
    monkeypatch.setattr("superpoint_open.training.selection.COHORT_LOCKS", {})
    monkeypatch.setattr(stage2_evaluation, "_read_locked_edge_inventory", lambda _paths: {})
    monkeypatch.setattr(runners, "_EvaluationRun", capture)
    with pytest.raises(runners.EvaluationError, match="explicit cuda:0"):
        runners._run_coco_detector(RepositoryPaths(tmp_path), checkpoint_path="ignored",
                                  run_id="manifest_test", mode="formal", device="cpu", limit=None)
    with pytest.raises(ManifestCaptured):
        runners._run_coco_detector(RepositoryPaths(tmp_path), checkpoint_path="ignored",
                                  run_id="manifest_test", mode="formal", device="cuda:0", limit=None)


def test_detector_progress_records_completed_images_and_checks_forward():
    import io
    import json
    import time
    from types import SimpleNamespace

    from superpoint_open.evaluation_runners import _DetectorProgress

    stream = io.StringIO()
    device = torch.device("cpu")
    progress = _DetectorProgress(SimpleNamespace(started=time.monotonic()), stream, device,
                                 {"calibration": 2, "trajectory": 1})
    model = torch.nn.Linear(1, 1).eval()
    image = torch.zeros(16, 1, 1, 1)
    progress.phase("calibration")
    progress.observe_forward(model, (image,), {"scores": image})
    progress.phase("calibration", "first")
    progress.phase("calibration", "second")
    progress.phase("trajectory")
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [(row["processed"], row["phase_processed"]) for row in rows] == [(0, 0), (2, 2), (2, 0)]
    assert rows[1]["planned"] == 3
    assert rows[1]["phase_remaining_seconds_estimate"] == 0
    assert rows[1]["observed_forward_batches"] == {"16": 1}
    with pytest.raises(ValueError, match="selected device and FP32"):
        progress.observe_forward(model, (image.half(),), {"scores": image})


def test_h64_counts_mutual_neighbors_and_uses_three_pixel_rmse():
    from superpoint_open.evaluation import directional_repeatability
    query = np.array([[1., 1.], [2., 1.], [6., 1.]])
    target = np.array([[1., 1.]])
    support = np.ones((10, 10), dtype=bool)
    result = directional_repeatability(query, target, np.eye(3), support, support,
                                       max_error_px=3.0, mutual=True)
    assert result["eligible"] == 3
    assert result["matched_1"] == result["matched_3"] == result["error_count_le5"] == 1


def test_pose_bootstrap_rejects_partial_pair_overlap():
    with pytest.raises(EvaluationError, match="shared pair IDs"):
        paired_pose_auc_bootstrap({0: 1.0, 1: 8.0}, {0: 2.0}, {0: "a", 1: "b"})


def test_stage2_boundary_evidence_distinguishes_frame_and_transition(monkeypatch):
    from superpoint_open.training.selection import ARTIFICIAL_CONDITIONS, ARTIFICIAL_THRESHOLDS

    points = np.array([[0, 0], [7, 120], [10, 120], [159, 120]], dtype=np.float64)
    scores = np.array([.1, .02, .02, .002], dtype=np.float32)
    def scores_without_inference_mask(_model, _image, _transforms):
        return points, scores, torch.zeros(240, 320)
    monkeypatch.setattr(stage2_evaluation, "_score_candidates", scores_without_inference_mask)
    monkeypatch.setattr(stage2_evaluation, "_artificial_ha_sequence", lambda _: (None, "a" * 64))
    rows = stage2_evaluation._artificial_rows(None)
    assert [(r["condition_id"], r["threshold"]) for r in rows] == [
        (case, threshold) for case in ARTIFICIAL_CONDITIONS for threshold in ARTIFICIAL_THRESHOLDS]
    result = next(r for r in rows if r["condition_id"] == "black_frame_8" and r["threshold"] == .001)
    assert result["detections"] == 4
    assert result["artifact_detections"] == 2
    assert result["boundary_artifact_detections"] == 2


def test_stage2_geometric_support_is_applied_before_nms(monkeypatch):
    scores = torch.zeros(240, 320)
    scores[3, 3] = .8
    scores[3, 4] = .7
    monkeypatch.setattr(stage2_evaluation, "ha100_score_map", lambda *a, **kw: (scores, None))
    support = np.ones((240, 320), dtype=bool)
    support[3, 3] = False
    points, _, raw = stage2_evaluation._score_candidates(None, None, None, support=support)
    np.testing.assert_array_equal(points, [[4, 3]])
    assert raw[3, 3] == .8


def test_native120_average_precision_is_independent_of_cardinality_assignment():
    from superpoint_open.evaluation_runners import _shapes_native120_detail, _shapes_native120_summary
    points, truth = np.array([[5, 5], [8, 5]]), np.array([[6, 5], [3, 5]])
    detail = _shapes_native120_detail(points, np.array([.8, .7]), truth)
    row = {"sample_id": "image", "detected": 2, "ground_truth": 2, "native120": detail}
    result = _shapes_native120_summary([row])
    assert result["GT_recall@3"] == 1
    assert result["AP@3"] == .5


def test_hpatches_metrics_against_hand_calculated_correspondences():
    from superpoint_open.evaluation_runners import _hpatches_pair_metric

    # Expected MNNs in query order: (0, 1) is exact and (1, 0) is 4 px off.
    # The third target has no mutual match and remains in the Top-K denominator.
    pair = {"pair_id": 0, "sequence": "i_hand", "image": 2, "alteration": "i",
            "image0": "a", "image1": "b", "image0_sha256": "a", "image1_sha256": "b", "gt_sha256": "gt"}
    features0 = {"keypoints": np.array([[20., 20.], [40., 20.], [60., 20.]]),
                 "descriptors": np.array([[1., 0.], [0., 1.], [.5, .5]], dtype=np.float32)}
    features1 = {"keypoints": np.array([[44., 20.], [20., 20.], [80., 20.]]),
                 "descriptors": np.array([[0., 1.], [1., 0.], [-1., 0.]], dtype=np.float32)}
    row, detail = _hpatches_pair_metric(pair, features0, features1, np.eye(3), top_k=3, mode="fixed")
    np.testing.assert_array_equal(detail["match_indices"], np.array([[0, 1], [1, 0]], dtype=np.int64), strict=True)
    np.testing.assert_array_equal(detail["forward_mnn_residual_px"], [0., 4.])
    assert (row["mnn_count"], row["matching_score_denominator"]) == (2, 3)
    assert [row[f"correct_mnn_{radius}"] for radius in (1, 3, 5)] == [1, 1, 2]
    assert [row[f"precision_{radius}"] for radius in (1, 3, 5)] == [.5, .5, 1.]
    assert [row[f"matching_score_{radius}"] for radius in (1, 3, 5)] == [1 / 3, 1 / 3, 2 / 3]
    assert row["estimation_failed"] and row["correct_3"] == 0
