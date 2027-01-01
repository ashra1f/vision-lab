import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from gauge import CHECKS, GRID, LAYOUTS, detect, fit_camera, residuals, summarize
from report import isolate_board


class GaugeTests(unittest.TestCase):
    def test_same_checks_for_both_layouts(self):
        self.assertEqual(len(set(CHECKS)), 46)
        for ids in LAYOUTS.values():
            self.assertTrue(set(ids).isdisjoint(CHECKS))

    def test_perfect_perspective(self):
        matrix = np.array([[29., -3., 90], [4., 31., 61], [.01, .03, 1.]])
        points = cv.perspectiveTransform(GRID[None], matrix)[0]
        for ids in LAYOUTS.values():
            np.testing.assert_allclose(residuals(points, ids), 0, atol=1e-4)

    def test_one_displaced_check(self):
        points = GRID.copy()
        points[CHECKS[0]] += [0.03, 0.04]
        errors = residuals(points, LAYOUTS["Wide"])
        self.assertAlmostEqual(errors[0], .05, places=6)
        np.testing.assert_allclose(errors[1:], 0, atol=1e-6)

    def test_invalid_fits(self):
        for bad in [GRID[:-1], np.zeros_like(GRID), GRID * np.nan]:
            with self.assertRaises(ValueError):
                residuals(bad, LAYOUTS["Center"])

    def test_no_target(self):
        with self.assertRaises(ValueError):
            detect(np.zeros((240, 320), np.uint8))

    @patch("gauge.cv.calibrateCamera", return_value=(0., None, None))
    def test_test_frame_never_used_for_intrinsics(self, calibrate):
        frames = {i: (None, GRID + i) for i in range(4)}
        fit_camera(frames, 2)
        np.testing.assert_array_equal(calibrate.call_args.args[1], [GRID, GRID + 1, GRID + 3])

    def test_strict_threshold_in_square_units(self):
        row = summarize({"a": {"errors": {"m": [.01, .05, .06]}}})["m"]
        self.assertEqual(row["over_five"], 1)
        self.assertEqual(row["median"], 5.)

    def test_display_masks_background_and_preserves_input(self):
        image = np.full((480, 640), 255, np.uint8)
        points = GRID[:, ::-1] * 30 + 100
        pixels, coords = isolate_board(image, points)
        self.assertEqual(pixels[0, 0], 28)
        self.assertEqual(pixels[240, 320], 255)
        self.assertTrue(np.all(coords > 0) and np.all(coords < [640, 480]))
        self.assertTrue((image == 255).all())
