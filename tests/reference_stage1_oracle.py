"""Optional subprocess oracle. All generated files stay in the supplied temporary directory."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from superpoint_open.paths import RepositoryPaths
from superpoint_open.shapes import generate_shapes, load_shapes_config
from superpoint_open.training.data import ShapesDataset
from superpoint_open.training.engine import _train_in_run
from superpoint_open.training.losses import full_hard_ce_65


def main():
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text())
    torch.set_num_threads(1)
    generate_shapes(RepositoryPaths(root), load_shapes_config(root / "configs/shapes_half_pixel.yaml"), fixture=True)
    data = root / "data/synthetic_shapes/fixtures/phase19c3_cpu_v1"
    common = dict(seed=config["seed"], augmentation=config["data"]["augmentation"])
    train = ShapesDataset(data, "training", **common)
    valid = ShapesDataset(data, "validation", validation_size=config["data"]["validation_images"], **common)
    sample = train[(0, 23)]
    torch.manual_seed(51)
    logits = torch.randn(2, 65, 2, 3, requires_grad=True)
    labels = torch.zeros(2, 16, 24)
    labels[:, 1, 1] = labels[:, 6, 6] = 1
    mask = torch.ones_like(labels)
    mask[1, :8, :8] = 0
    loss = full_hard_ce_65(logits, labels, mask)
    loss.backward()
    torch.save(dict(sample=sample, loss=loss.detach(), gradient=logits.grad,
                    rng=torch.get_rng_state()), root / "probe.pt")
    run = root / "private-run"
    run.mkdir()
    session = SimpleNamespace(run_dir=run, manifest={"git": {"commit": None, "clean": False},
                              "source_sha256": "0" * 64}, paths=SimpleNamespace(root=root),
                              add_output=lambda *_: None)
    _train_in_run(session=session, config=config, mode="custom", device="cpu",
                  target_device=torch.device("cpu"), train_data=train, validation_data=valid,
                  data_identity={}, recipe_sha="0" * 64, run_config_sha="0" * 64,
                  target_updates=config["optimizer"]["updates"], fixture_pause_at=None, resume_payload=None)


if __name__ == "__main__":
    main()
