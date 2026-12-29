"""Frozen Stage 2 selection rules and evidence validation."""
from __future__ import annotations
import math
from typing import Any

CANDIDATE_STEPS = (1000, 3000, 5000, 7000, 10000, 15000)
REQUIRED_EDGE_COHORTS = ("coco_monitor", "scannet_random", "scannet_edge_salient", "megadepth_random")
ARTIFICIAL_THRESHOLDS = (0.001, 0.015, 0.08)
ARTIFICIAL_CONDITIONS = (
    *(f"black_sweep_{width:02d}" for width in range(1, 33)),
    "black_frame_8", "black_frame_17", "bright_frame_8", "bright_frame_17",
    "diagonal_hard", "diagonal_soft",
)
COHORT_COUNTS = dict(zip(REQUIRED_EDGE_COHORTS, (191, 32, 5, 32)))
COHORT_LOCKS = {
    "monitor_cohort.json": "9a79e667666faca4d4d9484861ee1a083de9e3cd3d977a7f0a7b147d0ab60e06",
    "monitor_image_sha256.csv": "b624f386f29531e7a89ee87e6362a1d076b8cad1b4d173b7bad6bdacf4591d87",
}
NEAR_BEST_ABSOLUTE = 0.005



class SelectionError(ValueError):
    pass

class SelectionPending(SelectionError):
    pass

def _finite_metric(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise SelectionError(f"{label} must be a finite number")
    return float(value)

def select_checkpoint(metrics: dict[str, Any], *, cohort_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply the frozen near-best and tie-break order to six complete candidates."""
    if not isinstance(metrics, dict) or metrics.get("schema_version") != 1:
        raise SelectionError("selection metrics must use schema_version 1")
    if cohort_status is not None and cohort_status.get("status") != "READY":
        raise SelectionPending("fixed COCO/ScanNet/MegaDepth selection cohorts are incomplete")
    rows = metrics.get("candidates")
    if not isinstance(rows, list) or len(rows) != len(CANDIDATE_STEPS):
        raise SelectionError("selection requires exactly six candidate metric rows")
    by_step = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] not in CANDIDATE_STEPS:
            raise SelectionError("candidate row has an invalid or ineligible checkpoint step")
        if row["step"] in by_step:
            raise SelectionError("duplicate candidate checkpoint step")
        r3 = _finite_metric(row.get("pooled_ha100_cm200_r3"), f"step {row['step']} pooled R@3")
        if not 0 <= r3 <= 1:
            raise SelectionError("pooled R@3 must be in [0,1]")
        edge = row.get("edge8_fraction")
        if not isinstance(edge, dict) or set(edge) != set(REQUIRED_EDGE_COHORTS):
            raise SelectionError(f"step {row['step']} must include all four fixed Edge8 cohorts")
        edge_values = []
        for cohort in REQUIRED_EDGE_COHORTS:
            cohort_values = edge[cohort]
            if not isinstance(cohort_values, dict) or set(cohort_values) != {"top1000", "top2000"}:
                raise SelectionError(f"step {row['step']} {cohort} must include Top1000 and Top2000")
            for k in ("top1000", "top2000"):
                value = _finite_metric(cohort_values[k], f"step {row['step']} {cohort} {k}")
                if not 0 <= value <= 1:
                    raise SelectionError("Edge8 fraction must be in [0,1]")
                edge_values.append(value)
        artificial = row.get("artificial_boundary_detections")
        if not isinstance(artificial, list) or len(artificial) != 114:
            raise SelectionError(f"step {row['step']} must include all 38 artificial-boundary conditions")
        normalized_conditions = []
        for condition in artificial:
            if not isinstance(condition, dict) or set(condition) != {"condition_id", "threshold", "detections"}:
                raise SelectionError("artificial-boundary condition fields are invalid")
            threshold = _finite_metric(condition["threshold"], "artificial threshold")
            if threshold not in ARTIFICIAL_THRESHOLDS:
                raise SelectionError("artificial-boundary threshold is outside the frozen set")
            if type(condition["condition_id"]) is not str or not condition["condition_id"]:
                raise SelectionError("artificial-boundary condition ID is missing")
            if type(condition["detections"]) is not int or condition["detections"] < 0:
                raise SelectionError("artificial-boundary detections must be a nonnegative integer")
            normalized_conditions.append((condition["condition_id"], threshold))
        expected_conditions = {(condition_id, threshold) for condition_id in ARTIFICIAL_CONDITIONS
                               for threshold in ARTIFICIAL_THRESHOLDS}
        if set(normalized_conditions) != expected_conditions:
            raise SelectionError("artificial-boundary evaluation must cover the fixed 38 conditions"
                                 " at all three thresholds")
        cdf = _finite_metric(row.get("conditional_cdf_at_1"), f"step {row['step']} conditional CDF@1")
        rmse = _finite_metric(row.get("matched_rmse"), f"step {row['step']} matched RMSE")
        if not 0 <= cdf <= 1 or rmse < 0:
            raise SelectionError("conditional CDF@1 or RMSE is outside its valid range")
        by_step[row["step"]] = {
            **row,
            "pooled_ha100_cm200_r3": r3,
            "mean_edge8_fraction": (sum(edge_values[::2]) / 4 + sum(edge_values[1::2]) / 4) / 2,
            "artificial_detection_total": sum(value["detections"] for value in artificial),
            "conditional_cdf_at_1": cdf,
            "matched_rmse": rmse,
        }
    if set(by_step) != set(CANDIDATE_STEPS):
        raise SelectionError("candidate steps must be exactly 1k, 3k, 5k, 7k, 10k, 15k")
    best_r3 = max(row["pooled_ha100_cm200_r3"] for row in by_step.values())
    eligible = [row for row in by_step.values()
                if 100 * row["pooled_ha100_cm200_r3"] >= 100 * best_r3 - 0.5 - 1e-12]
    ranked = sorted(eligible, key=lambda row: (
        row["mean_edge8_fraction"], row["artificial_detection_total"],
        -row["conditional_cdf_at_1"], row["matched_rmse"], row["step"]))
    winner = ranked[0]
    return {
        "schema_version": 1, "status": "SELECTED", "selector": "phase10a_border8_fixed_v1",
        "candidate_steps": list(CANDIDATE_STEPS), "step_zero_is_candidate": False,
        "primary_metric": "pooled HA100 CM200 R@3",
        "best_primary_r3": best_r3, "near_best_band_absolute": NEAR_BEST_ABSOLUTE,
        "eligible_near_best_steps": [row["step"] for row in ranked],
        "tie_break_order": ["lowest mean Edge8 Top1000/Top2000 across four fixed cohorts",
                             "lowest sum of artificial detections over 38 conditions x 3 thresholds",
                             "highest conditional CDF@1", "lowest matched RMSE", "earliest update"],
        "winner_step": winner["step"],
        "winner_metrics": {key: winner[key] for key in (
            "pooled_ha100_cm200_r3", "mean_edge8_fraction", "artificial_detection_total",
            "conditional_cdf_at_1", "matched_rmse")},
        "ranking": [{"step": row["step"], **{key: row[key] for key in (
            "pooled_ha100_cm200_r3", "mean_edge8_fraction", "artificial_detection_total",
            "conditional_cdf_at_1", "matched_rmse")}} for row in ranked],
    }

def verify_per_image_evidence(metrics: dict[str, Any], *,
                              expected_trajectory: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
                              expected_edge: dict[str, list[dict[str, Any]]] | None = None) -> None:
    """Recompute Stage 2 aggregates from the sealed per-image producer output."""
    from ..evaluation import (STAGE2_ARTIFICIAL_PROTOCOL_ID, STAGE2_EDGE_PROTOCOL_ID,
                              STAGE2_TRAJECTORY_PROTOCOL_ID, canonical_sha256)

    evidence_by_step = metrics.get("per_image_evidence")
    if not isinstance(evidence_by_step, dict) or set(evidence_by_step) != {
            str(row["step"]) for row in metrics.get("candidates", [])}:
        raise SelectionError("formal Stage 2 metrics lack complete per-candidate per-image evidence")
    if metrics.get("per_image_evidence_sha256") != canonical_sha256(evidence_by_step):
        raise SelectionError("Stage 2 per-image evidence digest mismatch")
    trajectory_expected = None
    if expected_trajectory is not None:
        trajectory_expected = [(row["image_id"], row["image_sha256"], row["eval_homography_f32le_sha256"],
                                row["homography_sequence_sha256"]) for row in expected_trajectory]
    for candidate in metrics["candidates"]:
        step = candidate["step"]
        evidence = evidence_by_step[str(step)]
        if not isinstance(evidence, dict):
            raise SelectionError(f"step {step} per-image evidence is not an object")
        payload = {key: value for key, value in evidence.items() if key != "evidence_sha256"}
        if evidence.get("evidence_sha256") != canonical_sha256(payload):
            raise SelectionError(f"step {step} per-image evidence digest mismatch")
        if (evidence.get("step") != step or evidence.get("checkpoint_sha256") != candidate.get("checkpoint_sha256")
                or evidence.get("protocols") != {"trajectory": STAGE2_TRAJECTORY_PROTOCOL_ID,
                    "edge": STAGE2_EDGE_PROTOCOL_ID,
                    "artificial_boundary": STAGE2_ARTIFICIAL_PROTOCOL_ID}):
            raise SelectionError(f"step {step} per-image protocol or checkpoint identity differs")
        trajectory = evidence.get("trajectory_rows")
        if not isinstance(trajectory, list) or len(trajectory) != 256:
            raise SelectionError(f"step {step} trajectory evidence must contain all 256 ordered images")
        trajectory_ids = [row.get("image_id") if isinstance(row, dict) else None for row in trajectory]
        if len(set(trajectory_ids)) != 256:
            raise SelectionError(f"step {step} trajectory evidence has duplicate image IDs")
        if trajectory_expected is not None and [
                (row.get("image_id"), row.get("image_sha256"), row.get("homography_sha256"),
                 row.get("ha_sequence_sha256")) for row in trajectory] != trajectory_expected:
            raise SelectionError(f"step {step} trajectory evidence differs from the frozen image identity/order")
        pooled = {key: 0 for key in ("eligible", "matched_3", "error_count_le5", "error_count_le1")}
        pooled["squared_error_sum_le5"] = 0.0
        for image in trajectory:
            directions = image.get("directions")
            if not isinstance(directions, dict) or set(directions) != {"clean_to_warp", "warp_to_clean"}:
                raise SelectionError(f"step {step} trajectory direction evidence is incomplete")
            count_fields = {"clean_to_warp": ("selected_count_clean", "selected_count_warp"),
                            "warp_to_clean": ("selected_count_warp", "selected_count_clean")}
            for name, direction in directions.items():
                query_key, target_key = count_fields[name]
                query_count, target_count = image.get(query_key), image.get(target_key)
                if not isinstance(direction, dict):
                    raise SelectionError(f"step {step} trajectory direction row is invalid")
                eligible, matched3 = direction.get("eligible"), direction.get("matched_3")
                error5, error1 = direction.get("error_count_le5"), direction.get("error_count_le1")
                square = direction.get("squared_error_sum_le5")
                matched1, visible_targets = direction.get("matched_1"), direction.get("target_count")
                if (any(type(value) is not int for value in (eligible, matched3, error5, error1,
                                                            matched1, query_count, target_count, visible_targets))
                        or matched1 != error1
                        or not 0 <= visible_targets <= target_count <= 240 * 320
                        or not 0 <= error1 <= matched3 <= error5 <= eligible <= query_count <= 240 * 320
                        or type(square) not in (int, float) or not math.isfinite(float(square))
                        or not 0 <= square <= 25 * error5):
                    raise SelectionError(f"step {step} trajectory direction counts are inconsistent")
                for key, value in (("eligible", eligible), ("matched_3", matched3),
                                   ("error_count_le5", error5), ("error_count_le1", error1)):
                    pooled[key] += value
                pooled["squared_error_sum_le5"] += float(square)
        if candidate.get("trajectory_counts") != pooled:
            # JSON parsing yields exact integers and the producer writes one
            # FP64 sum in both locations, so exact equality is intentional.
            raise SelectionError(f"step {step} pooled trajectory counts differ from per-image evidence")
        eligible, matched3 = pooled["eligible"], pooled["matched_3"]
        error5, error1, square = (pooled["error_count_le5"], pooled["error_count_le1"],
                                  pooled["squared_error_sum_le5"])
        if not eligible or not error5 or not math.isclose(candidate["pooled_ha100_cm200_r3"], matched3 / eligible,
                                                           rel_tol=0, abs_tol=1e-12):
            raise SelectionError(f"step {step} pooled R@3 differs from per-image evidence")
        if (not math.isclose(candidate["conditional_cdf_at_1"], error1 / error5, rel_tol=0, abs_tol=1e-12)
                or not math.isclose(candidate["matched_rmse"], math.sqrt(square / error5), rel_tol=0, abs_tol=1e-12)):
            raise SelectionError(f"step {step} localization aggregates differ from per-image evidence")

        edge_rows = evidence.get("edge_rows")
        if not isinstance(edge_rows, list) or len(edge_rows) != 260:
            raise SelectionError(f"step {step} Edge8 evidence must contain all 260 images")
        edge_by_group: dict[str, list[dict[str, Any]]] = {group: [] for group in REQUIRED_EDGE_COHORTS}
        for edge_row in edge_rows:
            if not isinstance(edge_row, dict) or edge_row.get("group") not in edge_by_group:
                raise SelectionError(f"step {step} Edge8 row has an unknown cohort")
            edge_by_group[edge_row["group"]].append(edge_row)
        if expected_edge is not None:
            for group in REQUIRED_EDGE_COHORTS:
                expected_rows = expected_edge[group]
                observed_rows = edge_by_group[group]
                if [(row.get("image_id"), row.get("image_sha256")) for row in observed_rows] != [
                        (row["image_id"], row["image_sha256"]) for row in expected_rows]:
                    raise SelectionError(f"step {step} Edge8 identity/order differs for {group}")
        expected_count = COHORT_COUNTS
        for group in REQUIRED_EDGE_COHORTS:
            if len(edge_by_group[group]) != expected_count[group]:
                raise SelectionError(f"step {step} Edge8 evidence count differs for {group}")
            for k in (1000, 2000):
                values = []
                for edge_row in edge_by_group[group]:
                    counts = edge_row.get(f"top{k}")
                    if (not isinstance(counts, list) or len(counts) != 2
                            or any(type(value) is not int for value in counts)
                            or not 0 <= counts[0] <= counts[1] <= k):
                        raise SelectionError(f"step {step} Edge8 image counts are invalid: {group}/Top{k}")
                    values.append(counts)
                if values != candidate["edge8_counts"][group][f"top{k}"]:
                    raise SelectionError(f"step {step} Edge8 pooled counts differ from per-image evidence")
                mean = sum(outer / observed if observed else 0.0 for outer, observed in values) / len(values)
                if not math.isclose(mean, candidate["edge8_fraction"][group][f"top{k}"],
                                    rel_tol=0, abs_tol=1e-12):
                    raise SelectionError(f"step {step} Edge8 fraction differs from per-image evidence")

        artificial_rows = evidence.get("artificial_boundary_rows")
        if not isinstance(artificial_rows, list) or len(artificial_rows) != 114:
            raise SelectionError(f"step {step} artificial-boundary evidence must contain all 114 rows")
        expected_pairs = [(condition_id, threshold) for condition_id in ARTIFICIAL_CONDITIONS
                          for threshold in ARTIFICIAL_THRESHOLDS]
        pairs = [(row.get("condition_id"), row.get("threshold")) for row in artificial_rows
                 if isinstance(row, dict)]
        if pairs != expected_pairs or len(pairs) != len(artificial_rows):
            raise SelectionError(f"step {step} artificial-boundary identities/order differ")
        normalized = []
        for row in artificial_rows:
            detections, total = row.get("artifact_detections"), row.get("detections")
            if type(detections) is not int or type(total) is not int or not 0 <= detections <= total:
                raise SelectionError(f"step {step} artificial detection count is invalid")
            normalized.append({"condition_id": row["condition_id"], "threshold": row["threshold"],
                               "detections": detections})
        if normalized != candidate.get("artificial_boundary_detections"):
            raise SelectionError(f"step {step} artificial aggregate differs from per-image evidence")

def verify_metric_counts(metrics: dict[str, Any], *, require_per_image: bool = False,
                         expected_trajectory: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
                         expected_edge: dict[str, list[dict[str, Any]]] | None = None) -> None:
    """Check frozen denominators and, for formal exports, reaggregate image rows."""
    if require_per_image or "per_image_evidence" in metrics:
        verify_per_image_evidence(metrics, expected_trajectory=expected_trajectory,
                                  expected_edge=expected_edge)
    for row in metrics["candidates"]:
        step = row["step"]
        counts = row.get("trajectory_counts")
        required = {"eligible", "matched_3", "error_count_le5", "error_count_le1", "squared_error_sum_le5"}
        if not isinstance(counts, dict) or set(counts) != required:
            raise SelectionError(f"step {step} lacks pooled trajectory counts")
        eligible, hits, errors, cdf_hits = (counts[key] for key in (
            "eligible", "matched_3", "error_count_le5", "error_count_le1"))
        square_sum = _finite_metric(counts["squared_error_sum_le5"], "localization squared error sum")
        if (any(type(value) is not int for value in (eligible, hits, errors, cdf_hits))
                or not 0 <= cdf_hits <= hits <= errors <= eligible <= 256 * 2 * 240 * 320
                or errors == 0 or not 0 <= square_sum <= 25 * errors):
            raise SelectionError(f"step {step} pooled trajectory counts are inconsistent")
        if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in (
            (row["pooled_ha100_cm200_r3"], hits / eligible),
            (row["conditional_cdf_at_1"], cdf_hits / errors),
            (row["matched_rmse"], math.sqrt(square_sum / errors)),
        )):
            raise SelectionError(f"step {step} pooled trajectory metrics do not match their denominators")
        edge = row.get("edge8_counts")
        if not isinstance(edge, dict) or set(edge) != set(COHORT_COUNTS):
            raise SelectionError(f"step {step} lacks all fixed Edge8 count groups")
        for group, count in COHORT_COUNTS.items():
            by_k = edge[group]
            if not isinstance(by_k, dict) or set(by_k) != {"top1000", "top2000"}:
                raise SelectionError(f"step {step} lacks both Edge8 count cutoffs for {group}")
            for k in (1000, 2000):
                key = f"top{k}"
                image_counts = by_k[key]
                if (not isinstance(image_counts, list) or len(image_counts) != count
                        or any(not isinstance(item, list) or len(item) != 2
                               or any(type(value) is not int for value in item)
                               or not 0 <= item[0] <= item[1] <= k for item in image_counts)):
                    raise SelectionError(f"step {step} Edge8 counts are invalid for {group} {key}")
                mean = sum(outer / observed if observed else 0 for outer, observed in image_counts) / count
                if not math.isclose(mean, row["edge8_fraction"][group][key], rel_tol=0, abs_tol=1e-12):
                    raise SelectionError(f"step {step} Edge8 fraction does not match actual Top-K counts")
