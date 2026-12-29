"""Shared arguments for the evaluation scripts."""
import json
from pathlib import Path

from .evaluation_paths import EvaluationPaths


def add_run_arguments(parser, *, dataset):
    parser.add_argument("--checkpoint", required=True, help="compatible .pth state_dict")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("formal", "custom", "fixture"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), required=True)
    output_format = parser.add_mutually_exclusive_group()
    output_format.add_argument("--print-manifest", action="store_true",
                        help="print the complete completion manifest as JSON")
    output_format.add_argument("--json", action="store_true",
                        help="print the saved summary as machine-readable JSON")
    parser.add_argument("--limit", type=int, help="maximum pairs or images in custom mode")
    parser.add_argument("--workspace", default=".", help="workspace for relative paths and source identity")
    parser.add_argument("--dataset-root", help="explicit dataset directory")
    parser.add_argument("--output", help="output directory for evaluation runs")
    if dataset == "coco":
        parser.add_argument("--cohorts", help="directory containing fixed Stage 2 cohort files")
        parser.add_argument("--inventory", help="directory containing fixed Phase 9C edge inventory")


def evaluation_device(device):
    return "cuda:0" if device == "cuda" else device


def add_feature_arguments(parser):
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--nms-size", type=int)
    parser.add_argument("--top-k", type=int)


def evaluation_paths(args, dataset):
    roots = {dataset: args.dataset_root} if args.dataset_root and dataset != "shapes" else {}
    return EvaluationPaths(Path(args.workspace), datasets=roots, output=args.output,
        shapes=args.dataset_root if dataset == "shapes" else None,
        cohorts=getattr(args, "cohorts", None), inventory=getattr(args, "inventory", None))


def print_evaluation_result(result, *, paths, domain, print_manifest=False, machine_json=False):
    """Print concise completion details; full artifacts remain on disk."""
    if print_manifest:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    artifact_dir = paths.artifact_path(Path("runs") / "evaluations" / domain / result["run_id"])
    summary_path = artifact_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if machine_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return
    per_k = summary.get("per_k")
    top_k = "1000" if per_k and "1000" in per_k else next(iter(per_k or ()), None)
    aggregate = per_k[top_k] if top_k is not None else None
    if domain == "hpatches":
        metrics = _hpatches_metrics(aggregate)
        if "exact_3_5_per_k" in summary:
            metrics["exact"] = _hpatches_metrics(summary["exact_3_5_per_k"][top_k])
        metrics["evaluation_count"] = summary.get("executed_pair_count", result.get("row_count"))
    elif domain in ("megadepth1500", "scannet1500"):
        auc = aggregate["pose_auc"]
        metrics = {f"AUC@{angle}°": auc.get(str(angle)) for angle in (5, 10, 20)}
        metrics.update(evaluation_count=summary.get("executed_pair_count", result.get("row_count")),
                       failure_count=aggregate["failed_pairs_in_auc_denominator"])
    else:
        metrics = {key: summary[key] for key in
                   ("precision", "recall", "edge8_fraction", "artifact_detections", "detections")
                   if key in summary}
        for key in ("AP@1", "AP@3", "AP@5"):
            if key in summary.get("frozen_native120", {}):
                metrics[key] = summary["frozen_native120"][key]
        for profile in ("native", "ha100"):
            cm200 = summary.get(f"{profile}_repeatability_by_cm", {}).get("200")
            if cm200 is not None:
                metrics[f"{profile}_CM200_repeatability@3px"] = cm200["rate_3"]
        if "natural_edge8_pooled_numerator" in summary:
            denominator = summary.get("natural_edge8_pooled_denominator", 0)
            metrics["outer_edge_fraction"] = (summary["natural_edge8_pooled_numerator"] / denominator
                                               if denominator else 0.0)
        metrics["evaluation_count"] = next((summary[key] for key in
            ("images", "trajectory_pairs", "natural_edge_images", "artificial_boundary_rows", "rows")
            if key in summary), result.get("row_count"))
    if top_k is not None:
        metrics["top_k"] = int(top_k)
    payload = {"status": result.get("status"), "metrics": metrics,
               "elapsed_seconds": result.get("wall_seconds"), "result_dir": str(artifact_dir),
               "summary": str(summary_path)}
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def _hpatches_metrics(aggregate):
    return {"Precision@3px": aggregate["pooled_precision_3"],
            "Matching Score@3px": aggregate["pooled_matching_score_3"],
            "HAcc@3px": aggregate["homography_accuracy_3"]}
