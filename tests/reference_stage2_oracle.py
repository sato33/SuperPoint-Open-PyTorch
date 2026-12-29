"""Private-only subprocess oracle. The caller sets PYTHONPATH and disables bytecode."""
import sys
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import torch
from superpoint_open.coco import read_coco_stage2_image
from superpoint_open.model import MagicPoint
from superpoint_open.teachers import (ha100_score_map, positive_nms_candidates, sample_ha_sequence,
                                      calibrate_ha_threshold)
from superpoint_open.training.stage2_data import CocoStage2Dataset
from superpoint_open.training.provenance import sha256_file
from superpoint_open.training.losses import full_hard_ce_65

image_path, weights, device, output, labels_root = sys.argv[1:]
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = MagicPoint(channels=(8, 8, 16, 16, 16))
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model = model.to(device, memory_format=torch.channels_last).eval()
image = read_coco_stage2_image(image_path)[None].to(device, memory_format=torch.channels_last)
transforms, seed, digest = sample_ha_sequence("COCO_train2014_000000000001")
score, coverage = ha100_score_map(model, image, transforms.to(device))
points, values = positive_nms_candidates(score)
torch.manual_seed(123)
logits = torch.randn((1, 65, 3, 4), requires_grad=True)
labels = torch.zeros((1, 24, 32)); labels[0, 9, 9] = labels[0, 10, 10] = 1
torch.manual_seed(9)
loss = full_hard_ce_65(logits, labels, torch.ones_like(labels))
loss.backward()
legacy = Path(output).parent / ("legacy-" + device)
(legacy / "labels").mkdir(parents=True)
source = Path(labels_root) / "labels/0.npz"
shutil.copy(source, legacy / "labels/0.npz")
name = Path(image_path).name
manifest = {"schema_version": 1, "status": "COMPLETED", "dataset_id": "coco_train2014_stage2_v1",
            "image_count": 1, "training_id_order_sha256": "fixture",
            "labels": [{"image_id": name, "file": "labels/0.npz",
                        "sha256": sha256_file(legacy / "labels/0.npz")}]}
(legacy / "manifest.json").write_text(json.dumps(manifest))
cohorts = SimpleNamespace(training=[{"image_id": name, "relative_path": name}],
                          training_ids=[name], manifest={"training": {"id_order_sha256": "fixture"}})
aug = CocoStage2Dataset(Path(image_path).parent, legacy, cohorts, seed=7)[(0, 3)]
calibration = calibrate_ha_threshold([values] * 256)
torch.save({"augmentation": {k: v for k, v in aug.items() if isinstance(v, torch.Tensor)},
            "calibration": calibration, "seed": seed, "digest": digest, "score": score.cpu(), "coverage": coverage.cpu(),
            "points": points.cpu(), "values": values.cpu(), "loss": loss.detach(),
            "gradient": logits.grad}, output)
