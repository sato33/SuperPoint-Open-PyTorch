"""Optional local reference comparison. Set SUPERPOINT_REFERENCE to a package directory."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import torch

from superpoint_open import MagicPoint, SuperPoint, load_weights
from superpoint_open.inference import detect, extract

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
HASHES = {
    "magicpoint_synth_v1.pth": "7fbdfad0beace538667587e20fc70863ac3117c978c6b0cd87cc676cac8dd73f",
    "magicpoint_coco_v1.pth": "94e710e12e9d831a4e0bd7fe5df942d682bcd3f23fbcdd169043b2c211012e77",
    "superpoint-open_v1.pth": "fe26343cc0084cfb5ed678178bbee7a46cd26d24b0bd5880e6a047cd430f2a72",
}


class ReferenceTests(unittest.TestCase):
    def test_formal_models(self):
        if not all((MODEL_DIR / name).exists() for name in HASHES):
            self.skipTest("Formal weights are not distributed")
        for name, digest in HASHES.items():
            path = MODEL_DIR / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = load_weights(path)
            direct = (SuperPoint() if "superpoint" in name else MagicPoint())
            direct.load_state_dict(state, strict=True)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, direct.state_dict()[key]), key)

    def test_private_parity(self):
        reference = os.environ.get("SUPERPOINT_REFERENCE")
        if not reference:
            self.skipTest("Reference package not supplied")
        package = Path(reference)
        spec = importlib.util.spec_from_file_location(
            "reference_superpoint", package / "__init__.py",
            submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        from reference_superpoint.inference import extract as reference_extract, box_nms
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for name in HASHES:
                path = MODEL_DIR / name
                state = torch.load(path, map_location="cpu", weights_only=True)
                is_sp = "superpoint" in name
                cls = SuperPoint if is_sp else MagicPoint
                ref_cls = module.SuperPoint if is_sp else module.MagicPoint
                torch.manual_seed(5)
                model = cls()
                torch.manual_seed(5)
                original = ref_cls()
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, original.state_dict()[key]), key)
                model.load_state_dict(state, strict=True)
                original.load_state_dict(state, strict=True)
                for dtype in (torch.float32, torch.float64):
                    model.to(device=device, dtype=dtype).eval()
                    original.to(device=device, dtype=dtype).eval()
                    image = torch.rand(1, 1, 32, 40, device=device, dtype=dtype)
                    with torch.inference_mode():
                        out, expected = model(image), original(image)
                        for key in out:
                            torch.testing.assert_close(out[key], expected[key], rtol=0, atol=0)
                        if is_sp:
                            actual = extract(model, image, top_k=40)[0]
                            target = reference_extract(original, image, top_k=40)[0]
                            for key in ("keypoints", "scores", "descriptors"):
                                torch.testing.assert_close(getattr(actual, key), getattr(target, key), rtol=0, atol=0)
                        else:
                            actual = detect(model, image, top_k=40)[0]
                            points, scores = box_nms(expected["scores"][0], top_k=40)
                            torch.testing.assert_close(actual.keypoints, points, rtol=0, atol=0)
                            torch.testing.assert_close(actual.scores, scores, rtol=0, atol=0)
