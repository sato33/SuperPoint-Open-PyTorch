import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from superpoint_open import MagicPoint, SuperPoint, load_weights, save_weights
from superpoint_open.inference import box_nms, detect, extract, sample_descriptors_at_points


class InferenceTests(unittest.TestCase):
    def test_weight_roundtrip(self):
        for model_type in (MagicPoint, SuperPoint):
            model = model_type(channels=(8, 8, 16, 16, 32)).eval()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pth"
                save_weights(model, path)
                loaded = load_weights(path)
                self.assertEqual(type(loaded), model_type)
                for key, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(tensor, loaded.state_dict()[key]), key)
                direct = model_type(channels=(8, 8, 16, 16, 32))
                direct.load_state_dict(torch.load(path, weights_only=True), strict=True)

    def test_detection_and_extraction(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            image = torch.rand(2, 1, 25, 31, device=device)
            mp = MagicPoint().to(device).eval()
            sp = SuperPoint().to(device).eval()
            points = detect(mp, image, top_k=12)
            features = extract(sp, image, top_k=12)
            self.assertEqual(len(points), 2)
            self.assertEqual(features[0].descriptors.shape, (12, 256))
            self.assertEqual(points[0].image_size, (31, 25))
            self.assertTrue(torch.isfinite(features[0].descriptors).all())
            self.assertEqual(extract(sp, image[:0]), [])
            self.assertEqual(detect(mp, image[:0]), [])

    def test_nms_and_sampling(self):
        scores = torch.zeros(16, 16)
        scores[2, 2] = scores[2, 3] = 0.8
        points, values = box_nms(scores, size=4, threshold=0.5)
        self.assertTrue(torch.equal(points, torch.tensor([[2., 2.]])))
        self.assertEqual(len(values), 1)
        descriptors, valid = sample_descriptors_at_points(
            torch.ones(1, 256, 2, 2), torch.tensor([[3.5, 3.5], [-1., 0.]]), (16, 16))
        self.assertEqual(valid.tolist(), [True, False])
        self.assertAlmostEqual(descriptors[0].norm().item(), 1.0, places=5)

    def test_matching(self):
        try:
            from superpoint_open.matching import mutual_nearest_matches
        except ImportError:
            self.skipTest("OpenCV is optional")
        a = np.array([[0., 1.], [1., 0.]], dtype=np.float32)
        indices, distances = mutual_nearest_matches(a, a[::-1].copy())
        np.testing.assert_array_equal(indices, [[0, 1], [1, 0]])
        np.testing.assert_allclose(distances, 0)
        self.assertEqual(mutual_nearest_matches(a[:0], a)[0].shape, (0, 2))
