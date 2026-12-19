import unittest
import numpy as np
from review import evaluate, uncertainty


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[10., 0.], [1., 1.1], [1., 5.]])
        self.y = np.array([0, 0, 1])

    def test_budget(self):
        report = evaluate(self.x, self.y, 1)
        self.assertAlmostEqual(report["random_expected"], 1 / 3)
        for key in ("confidence", "margin"):
            self.assertEqual(report[key], {"flagged": 1, "remaining_error": 0.})

    def test_ties_use_input_order(self):
        row = evaluate(np.zeros((2, 2)), np.array([1, 0]), 1)
        self.assertEqual(row["margin"]["flagged"], 1)

    def test_shift_invariance(self):
        for key, scores in uncertainty(self.x).items():
            np.testing.assert_allclose(scores, uncertainty(self.x + 10000)[key])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evaluate(self.x, self.y, 3)
        with self.assertRaises(ValueError):
            uncertainty(np.array([[np.nan, 0.]]))
