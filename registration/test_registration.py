import unittest

import numpy as np
from skimage import data

from align import fit, register
from benchmark import grid_error, queries, summarize


class RegistrationTests(unittest.TestCase):
    def test_empty_frame(self):
        image = np.zeros((200, 300), dtype=np.uint8)
        for method in ("ORB", "SIFT"):
            self.assertIsNone(register(image, image, method).export()["homography"])

    def test_degenerate_line(self):
        line = np.float32([[i, i] for i in range(20)])
        self.assertIsNone(fit(line, line, (200, 200)).export()["homography"])

    def test_many_points_in_small_patch(self):
        small = np.float32(np.mgrid[0:10, 0:10].reshape(2, -1).T)
        result = fit(small, small, (200, 200))
        self.assertEqual(result.inliers, 100)
        self.assertEqual(result.reason, "local support")
        self.assertIsNone(result.export()["homography"])

    def test_spread_translation(self):
        points = np.float32(np.mgrid[0:101:20, 0:101:20].reshape(2, -1).T)
        result = fit(points, points + 2, (101, 101))
        self.assertEqual(result.reason, "accept")
        self.assertAlmostEqual(result.coverage, 1)
        self.assertAlmostEqual(grid_error((101, 101), np.eye(3), result.matrix),
                               np.sqrt(8), places=5)

    def test_warped_photo(self):
        ref = data.camera()
        _, view, truth = next(queries(ref))
        result = register(ref, view)
        self.assertEqual(result.reason, "accept")
        self.assertLess(grid_error(ref.shape, truth, result.matrix), 5)

    def test_rejection_and_negative_accounting(self):
        row = dict(method="ORB", ms=1, case="blur", estimated=True,
                   inliers=15, decision="local support", correct=True)
        rows = [row, dict(row, case="other-grass", correct=False)]
        guarded = summarize(rows, "ORB", "guarded")
        self.assertEqual((guarded["rejected"], guarded["false_matches"]), (1, 0))
        raw = summarize(rows, "ORB", "raw")
        self.assertEqual((raw["good"], raw["bad"], raw["false_matches"]), (1, 0, 1))
