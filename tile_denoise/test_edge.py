import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from edge import Patches, SIDE, SIGMA, convert, infer, session
from tiles import Denoiser, predict


class EdgeTest(unittest.TestCase):
    def test_test_scene_never_calibrates(self):
        with self.assertRaises(ValueError):
            Patches(["coffee", "brick"], SIGMA)

    def test_matched_calibration_crops(self):
        clean = Patches(["coffee"], 0.)
        noisy = Patches(["coffee"], SIGMA)
        repeat = Patches(["coffee"], SIGMA)
        for _ in range(8):
            x = clean.get_next()["image"]
            y = noisy.get_next()["image"]
            np.testing.assert_array_equal(y, repeat.get_next()["image"])
            self.assertEqual(y.shape, (1, 1, SIDE, SIDE))
            self.assertTrue(0 <= y.min() < y.max() <= 1)
            self.assertLess(float(np.mean((x-y)**2)), .015)
            self.assertFalse(np.array_equal(x, y))
        self.assertIsNone(clean.get_next())

    def test_dynamic_width_and_height(self):
        torch.manual_seed(19)
        model = Denoiser().eval()
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as folder:
            for label, path in convert(model, Path(folder)).items():
                engine = session(path)
                for shape in [(27, 31), (48, 65)]:
                    image = rng.random(shape, dtype=np.float32)
                    output = infer(engine, image)
                    self.assertEqual(output.shape, shape)
                    self.assertTrue(np.isfinite(output).all())
                    self.assertTrue(0 <= output.min() <= output.max() <= 1)
                    if label == "FP32":
                        np.testing.assert_allclose(output, predict(model, image), atol=1e-5, rtol=0)
