"""Small deterministic calibration and pilot metric probes for reference comparison."""
import json
import numpy as np
import torch
from superpoint_open.evaluation import bidirectional_homography_metrics
from superpoint_open.training.stage3_teacher import (
    calibrate_generation_threshold, calibrate_retain_threshold, canonical_sha256,
    evaluate_stage3_quality_gates)
from superpoint_open.training.stage3_pilot import _seam_row, _black_frame_measure

torch.set_num_threads(1)
points = np.array([[30, 30], [70, 70], [100, 100], [150, 150]], np.float32)
scores = np.array([.1, .2, .3, .4], np.float32)
caches = [dict(image_id=i, candidates=[(points, scores)], origins=[(0, 0)],
               source_hw=(240, 320), cache_floor=.0001) for i in ("a", "b")]
generation = calibrate_generation_threshold(caches, calibration_ids=["a"], comparison_ids=["b"],
    target_mean=4, comparison_target_mean=4, expected_calibration_images=1,
    expected_comparison_images=1, reference_profile_id="custom")
views = lambda i: [dict(image_id=i, view=v, points=points[:2], scores=np.array([.8, .8], np.float32),
    geometry_valid=np.ones(2, bool), valid=np.ones((240, 320), bool)) for v in ("view0", "view1")]
retain = calibrate_retain_threshold(views("a"), calibration_ids=["a"], comparison_ids=["b"],
    calibration_view_ids=["a"], comparison_view_ids=["b"], target_mean=2, comparison_target_mean=2,
    comparison_views=views("b"), expected_calibration_images=1, expected_comparison_images=1,
    expected_calibration_eligible_images=1, expected_comparison_eligible_images=1, reference_profile_id="custom")
export = dict(candidates=[(points, scores), (points, scores)], origins=[(0, 0), (0, 256)],
              source_hw_tuple=(240, 576), tile_hw_tuple=(240, 320))
seam = _seam_row(export, .08)
mask = np.zeros((240, 320), bool)
mask[:8] = True
black = _black_frame_measure(points, mask, dict(formal_artifact_detections=0, control_artifact_detections=0))
h = bidirectional_homography_metrics(points, points + np.array([1, 0]), np.array(
    [[1., 0, 1], [0, 1, 0], [0, 0, 1]]), np.ones((240, 320), bool), np.ones((240, 320), bool))
digest = "a" * 64
metrics = dict(identity=dict.fromkeys(("selection_parent_sha256", "teacher_parent_sha256",
    "initialization_parent_sha256", "candidate_checkpoint_sha256", "expected_candidate_checkpoint_sha256"), digest),
    parity=dict(cache_to_direct_exact=True, point_arrays_exact=True, score_arrays_exact=True),
    generation=dict(comparison_manifest_verified=True, comparison_order_verified=True,
        comparison_checkpoint_identity_verified=True, comparison_labels_and_scores_identity=True,
        calibration_relative_residual=0., comparison_relative_residual=0., calibration_images=128, comparison_images=384),
    retain=dict(calibration_relative_residual=0., comparison_relative_residual=0.,
        comparison_empty_view_rate=0., calibration_views=252, comparison_views=764),
    homography=dict(reference_r1=.5, candidate_r1=.5, reference_r3=.8, candidate_r3=.8,
        reference_rmse=1., candidate_rmse=1., images=64),
    seam=dict(reference_0_8_points=100, candidate_0_8_points=100,
        reference_0_8_pixel_area=100., candidate_0_8_pixel_area=100.),
    black_frame_artifacts=dict(fixture_ids=["black_frame_8", "black_frame_17"],
        all_reference_conditions_present=True, new_isolated_responses=0))
metrics["identity"].update(selection_receipt_verified=True, selected_checkpoint_verified=True,
                           candidate_checkpoint_bytes_verified=True)
import copy
failures = [
    ("identity", "selection_receipt_verified", False), ("parity", "cache_to_direct_exact", False),
    ("generation", "comparison_manifest_verified", False),
    ("generation", "calibration_relative_residual", .021), ("generation", "comparison_relative_residual", .101),
    ("retain", "calibration_relative_residual", .021), ("retain", "comparison_relative_residual", .101),
    ("retain", "comparison_empty_view_rate", .011), ("homography", "candidate_r1", .47),
    ("homography", "candidate_r3", .77), ("homography", "candidate_rmse", 1.11),
    ("seam", "candidate_0_8_points", 79), ("black_frame_artifacts", "new_isolated_responses", 1)]
failed_gates = []
for section, key, value in failures:
    altered = copy.deepcopy(metrics)
    altered[section][key] = value
    failed_gates.append(evaluate_stage3_quality_gates(altered))
result = dict(generation=generation, retain=retain, seam=seam, black=black, homography=h,
              gates=evaluate_stage3_quality_gates(metrics), failed_gates=failed_gates)
print(json.dumps({k: canonical_sha256(v) for k, v in result.items()}, sort_keys=True))
