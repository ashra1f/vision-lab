import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tiles import Denoiser, predict, run_file, tiled
from demo import TRAIN, TEST, seam_mask


class TilingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        cls.net = Denoiser().eval()
        cls.image = np.random.default_rng(42).random((43, 61), dtype=np.float32)

    def test_partial_tiles_and_tiny_frames(self):
        for size in (1, 3, 10, 64):
            image = self.image[:5, :7] if size < 4 else self.image
            out = np.full_like(image, np.nan)
            tiled(self.net, image, out, size, self.net.radius)
            np.testing.assert_allclose(out, predict(self.net, image), atol=1e-5, rtol=0)

    def test_missing_context_changes_only_seams(self):
        out = np.empty_like(self.image)
        pixels = tiled(self.net, self.image, out, 16, 0)
        error = np.abs(out - predict(self.net, self.image))
        mask = seam_mask(self.image.shape, 16, 4)
        self.assertEqual(pixels, self.image.size)
        self.assertLess(error[~mask].max(), 1e-5)
        self.assertGreater(error[mask].max(), 1e-4)

    def test_reject_bad_inputs(self):
        for out in (self.image, self.image.T, self.image.astype(float)):
            with self.assertRaises(ValueError):
                tiled(self.net, self.image, out)
        for size, halo in [(0, 4), (8, -1)]:
            with self.assertRaises(ValueError):
                tiled(self.net, self.image, self.image.copy(), size, halo)

    def test_mapped_roundtrip_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.npy", Path(tmp) / "out.npy"
            np.save(src, self.image)
            run_file(self.net, src, dst, 13)
            np.testing.assert_allclose(np.load(dst), predict(self.net, self.image), atol=1e-5)
            with self.assertRaises(FileExistsError):
                run_file(self.net, src, src, 13)
            np.testing.assert_array_equal(np.load(src), self.image)

    def test_scene_split(self):
        self.assertFalse(set(TRAIN) & set(TEST))


if __name__ == "__main__":
    unittest.main()
