"""Small deterministic evaluation fixture, run in a separate source environment."""
import argparse
import numpy as np
import torch

from superpoint_open.evaluation import (
    estimate_pose_v3, official_pose_auc, paired_pose_auc_bootstrap,
    resize_intrinsics_colmap, resize_intrinsics_scannet,
)
from superpoint_open.evaluation_runners import (
    _features, _hpatches_pair_metric, _depth_reprojection, _shape_point_metrics,
    _bootstrap_hpatches_metric,
)
from superpoint_open.model import SuperPoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = SuperPoint(channels=(4, 4, 8, 8, 8)).to(args.device).eval()
    model.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True))
    rng = np.random.default_rng(41)
    image = rng.integers(0, 256, (64, 80), dtype=np.uint8)
    features = _features(model, image, nms_size=8, threshold=0.001, top_k=32,
                         descriptor_profile="hpatches_legacy_global_v2")
    features.pop("descriptors_exact", None)
    exact_features = _features(model, image, nms_size=8, threshold=0.001, top_k=32,
                               descriptor_profile="exact_pixel_center_v3")
    exact_features.pop("descriptors_exact", None)
    points = rng.uniform([10, 10], [70, 55], (40, 2))
    shifted = points + [2., 1.]
    descriptors = np.eye(40, dtype=np.float32)
    first = {"keypoints": points, "descriptors": descriptors}
    second = {"keypoints": shifted, "descriptors": descriptors}
    pair = dict(pair_id=0, sequence="i_fixture", image=2, alteration="i",
                image0="i_fixture/1", image1="i_fixture/2", image0_sha256="a",
                image1_sha256="b", gt_sha256="c")
    H = np.array([[1., 0, 2], [0, 1, 1], [0, 0, 1]])
    hp, detail = _hpatches_pair_metric(pair, first, second, H, top_k=40, mode="fixed")
    K = np.array([[70., 0, 40], [0, 70, 32], [0, 0, 1]])
    camera = {"K": K, "dist": np.zeros(4)}
    xyz = np.column_stack((rng.uniform(-1, 1, 80), rng.uniform(-1, 1, 80), rng.uniform(3, 8, 80)))
    translation = np.array([0.25, 0.01, 0.0])
    def project(x):
        p = (K @ x.T).T
        return p[:, :2] / p[:, 2:]
    pose = estimate_pose_v3(project(xyz), project(xyz + translation), camera, camera,
        np.eye(3), translation, seed=1739, convention="integer_pixel_center")
    depth = np.full((480, 640), 2000, np.uint16)
    T = np.eye(4)
    T[0, 3] = .01
    reprojection = _depth_reprojection(points, shifted, depth, depth, K, K, K, T, (64, 80))
    rows_a = [{"pair_id": i, "sequence": s, "image": 2, "precision_3": v}
              for i, (s, v) in enumerate([("a", .1), ("b", .3), ("c", .5)])]
    rows_b = [{**row, "precision_3": row["precision_3"] + .1} for row in rows_a]
    bootstrap = _bootstrap_hpatches_metric(rows_a, rows_b, key="precision_3", replicates=2000, seed=0)
    result = dict(features=features, exact_features=exact_features, hpatches=hp, detail=detail, pose=pose,
        auc=official_pose_auc([0., 3., 9., float("inf")]),
        pose_bootstrap=paired_pose_auc_bootstrap({0: 2., 1: 9.}, {0: 3., 1: 11.},
            {0: "a", 1: "b"}, replicates=2000, seed=0),
        colmap=resize_intrinsics_colmap(K, (.5, .25)),
        scannet=resize_intrinsics_scannet(K, (40, 16), (80, 64)),
        depth=reprojection, detector=_shape_point_metrics(points, shifted),
        bootstrap=bootstrap)
    torch.save(result, args.output)


if __name__ == "__main__":
    main()
