"""Run identical numerical probes in the selected installation, without modifying it."""
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import time
import numpy as np
import torch
from superpoint_open.model import MagicPoint
from superpoint_open.training.stage3_geometry import render_stage3_pair, stage3_pair_collate
from superpoint_open.training.stage3_loss import f010_positive_mask, f010_positive_mask_oracle
from superpoint_open.training.stage3_training import initialize_superpoint_from_magicpoint, _stage3_forward_loss
from superpoint_open.training.stage3_teacher import (
    export_full_image_teacher, homographic_adaptation_tiles, sample_tile_homographies)

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--device", default="cpu")
args = p.parse_args()
torch.set_num_threads(1)
torch.manual_seed(123)
device = torch.device(args.device)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
parent = MagicPoint(channels=(8, 8, 16, 16, 16))
model, initial = initialize_superpoint_from_magicpoint(parent, seed=0, channels=(8, 8, 16, 16, 16))
model = model.to(device)
image = torch.rand((1, 256, 336), generator=torch.Generator().manual_seed(88))
points = torch.tensor([[40., 40.], [70., 80.], [140., 160.], [220., 120.], [70., 80.]])
scores = torch.tensor([.9, .8, .7, .6, .5])
sample = render_stage3_pair(image, points, scores, seed=0, draw=13, retain_threshold=.08,
                           photo_config={"enable": True, "random_order": True,
                               "primitives": ["random_brightness", "random_contrast"],
                               "params": {"random_brightness": {"max_abs_change": 50},
                                          "random_contrast": {"strength_range": [.5, 1.5]}}},
                           coverage=torch.ones(256, 336, dtype=torch.uint8))
batch = stage3_pair_collate([sample])
loss = _stage3_forward_loss(model, batch, device)
loss["total"].backward()
positive = f010_positive_mask(batch["homography"].to(device), (30, 40), (30, 40))
small_h = batch["homography"].to(device)
oracle = f010_positive_mask_oracle(small_h, (3, 4), (3, 4))
assert torch.equal(f010_positive_mask(small_h, (3, 4), (3, 4)), oracle)
arrays = {"initial": np.asarray(initial), "positive": positive.cpu().numpy(),
          "loss": np.asarray([float(loss[k].detach().cpu()) for k in
                               ("total", "detector_view0", "detector_view1", "descriptor")]),
          "image": sample["image"].numpy(), "warped": sample["warped_image"].numpy(),
          "keymap": sample["keypoint_map"].numpy(), "warped_keymap": sample["warped_keypoint_map"].numpy(),
          "homography": sample["homography_fp64"].numpy(),
          "rng": torch.get_rng_state().numpy()}
for name, value in model.state_dict().items():
    arrays["state_" + name] = value.detach().cpu().numpy()
for name, param in model.named_parameters():
    if param.grad is not None:
        arrays["grad_" + name] = param.grad.detach().cpu().numpy()

if device.type == "cuda":
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
parent.eval().to(device)
if device.type == "cuda":
    import superpoint_open.training.stage3_pipeline as pipeline
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(pipeline, "_prepare_teacher"):
        teacher = pipeline._prepare_teacher(parent, device)
    else:
        teacher = pipeline._prepare_cuda_teacher(parent, device)
else:
    teacher = parent
adaptation = {"num": 100, "valid_border_margin": 3, "filter_counts": 0,
    "homographies": {"translation": True, "rotation": True, "scaling": True,
        "perspective": True, "scaling_amplitude": .2, "perspective_amplitude_x": .2,
        "perspective_amplitude_y": .2, "patch_ratio": .85, "max_angle": 3.141592653589793,
        "allow_artifacts": True}}
tile = image[:, :240, :320].unsqueeze(0).to(device)
valid = torch.ones_like(tile)
transforms = sample_tile_homographies(0, "probe", 0, 0, adaptation=adaptation)[None]
if device.type == "cuda":
    homographic_adaptation_tiles(teacher, tile, valid, transforms, channels_last=True)
    torch.cuda.synchronize()
times = []
for _ in range(3):
    start = time.perf_counter()
    prob, count = homographic_adaptation_tiles(teacher, tile, valid, transforms, channels_last=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
arrays["seconds"] = np.asarray(times)
arrays["prob"] = prob.cpu().numpy()
arrays["count"] = count.cpu().numpy()
exported = export_full_image_teacher(teacher, tile, "probe", seed=0, generation_threshold=.0001,
    adaptation=adaptation, channels_last=True, precomputed_transforms=transforms)
arrays["points"] = exported["points"]
arrays["scores"] = exported["scores"]
arrays["coverage"] = exported["coverage"]
arrays["cache"] = np.asarray(exported["candidate_cache_sha256"])
np.savez(args.output, **arrays)
