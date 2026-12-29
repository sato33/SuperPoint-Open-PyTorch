"""Run three private-reference Border8 updates on the public fixture."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import torch
from torch.utils.data import DataLoader

from superpoint_open.model import MagicPoint
from superpoint_open.training.data import DrawSampler, _collate_rows
from superpoint_open.training.losses import full_hard_ce_65
from superpoint_open.training.stage2_data import CocoStage2Dataset

images, labels, weights, device, output = sys.argv[1:]
labels = Path(labels)
legacy = Path(output).parent / ("train-legacy-" + device)
legacy.mkdir()
(legacy / "labels").symlink_to(labels / "labels", target_is_directory=True)
manifest = json.loads((labels / "manifest.json").read_text())
manifest.update(dataset_id="coco_train2014_stage2_v1", training_id_order_sha256="fixture")
(legacy / "manifest.json").write_text(json.dumps(manifest))
ids = [r["image_id"] for r in manifest["labels"]]
cohorts = SimpleNamespace(training=[{"image_id": i, "relative_path": i} for i in ids],
                          training_ids=ids, manifest={"training": {"id_order_sha256": "fixture"}})
torch.set_num_threads(1)
cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = device == "cuda"
model = MagicPoint(channels=(8, 8, 16, 16, 16))
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model = model.to(device, memory_format=torch.channels_last).train()
optimizer = torch.optim.Adam(model.parameters(), lr=.001)
torch.manual_seed(0)
if device == "cuda":
    torch.cuda.manual_seed_all(0)
data = CocoStage2Dataset(images, legacy, cohorts, seed=0)
generator = torch.Generator().manual_seed(821)
loader = DataLoader(data, batch_size=1, sampler=DrawSampler(len(data), 1, 0, 3, 0),
                    generator=generator, num_workers=0, drop_last=True,
                    pin_memory=device == "cuda", collate_fn=_collate_rows)
for batch in loader:
    image = batch["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
    optimizer.zero_grad(set_to_none=True)
    loss = full_hard_ce_65(model(image)["logits"], batch["keypoint_map"].to(device, non_blocking=True),
                           batch["valid_mask"].to(device, non_blocking=True))
    loss.backward()
    optimizer.step()
torch.save({"model_state": {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
            "loader_rng": generator.get_state()}, output)
