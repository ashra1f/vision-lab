import unittest

import numpy as np

from exposure import CORRECT, MISSING, UNKNOWN, WRONG, cross_check, evaluate, exposures, variants


class ExposureTests(unittest.TestCase):
    def test_code_values_clip_instead_of_wrapping(self):
        image = np.array([[200, 200, 200]], dtype=np.uint8)
        cases = dict(exposures(image))
        np.testing.assert_array_equal(cases["Original"], image)
        np.testing.assert_array_equal(cases["Dim"], [[110, 110, 110]])
        np.testing.assert_array_equal(cases["Clipped"], [[255, 255, 255]])
        np.testing.assert_array_equal(cases["Gradient"], [[70, 135, 200]])

    def test_invalid_projection_does_not_wrap_or_round_inside(self):
        forward = np.array([[0.1, 2, np.nan, -1]])
        reverse = np.array([[0, 0, 0, 2]])
        self.assertTrue(np.isnan(cross_check(forward, reverse)).all())

    def test_right_coordinates_and_inclusive_tolerance(self):
        forward = np.array([[np.nan, 1, 1, 1, 1.2]])
        reverse = np.array([[2, 2.01, np.nan, 1, 10]])
        np.testing.assert_allclose(cross_check(forward, reverse), [[np.nan, 1, np.nan, np.nan, 1.2]])

    def test_shift_survives_reversed_matching(self):
        left = np.random.default_rng(42).integers(256, size=(80, 256), dtype=np.uint8)
        right = dict(exposures(np.roll(left, -12, axis=1)))["Dim"]
        maps = dict(variants(left, right))
        checked = maps["Equalized + check"]
        self.assertGreater((abs(checked[10:-10, 80:-80] - 12) < 0.5).mean(), 0.98)
        keep = np.isfinite(checked)
        np.testing.assert_array_equal(checked[keep], maps["Equalized"][keep])

    def test_denominators_and_boundary(self):
        labels, row = evaluate(np.array([2, 3, np.nan, 0]), np.array([0, 0, 1, np.inf]))
        np.testing.assert_array_equal(labels, [CORRECT, WRONG, MISSING, UNKNOWN])
        self.assertEqual(row["usable"], 1 / 3)
        self.assertEqual(row["coverage"], 2 / 3)
        self.assertEqual(row["risk"], 1 / 2)

    def test_abstention_has_no_measured_risk(self):
        _, row = evaluate(np.array([np.nan]), np.array([1]))
        self.assertIsNone(row["risk"])
        self.assertEqual(row["usable"], 0)

    def test_unsigned_disparities_do_not_wrap(self):
        labels, _ = evaluate(np.array([2], dtype=np.uint8), np.array([3], dtype=np.uint8))
        self.assertEqual(labels[0], CORRECT)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            cross_check(np.zeros((3, 5)), np.zeros((5, 3)))
        with self.assertRaises(ValueError):
            evaluate(np.zeros(2), np.full(2, np.nan))
