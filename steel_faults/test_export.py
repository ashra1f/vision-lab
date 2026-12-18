import unittest
import numpy as np
from train import dataset, verify


class ExportTests(unittest.TestCase):
    def test_bad_archive(self):
        with self.assertRaises(ValueError):
            dataset(b"invalid")

    def test_close_logits(self):
        a = np.array([[0., 1.]])
        self.assertLess(verify(a, a + 1e-6), 1e-4)

    def test_near_tie_flip(self):
        with self.assertRaises(AssertionError):
            verify(np.array([[0., 1e-6]]), np.array([[1e-6, 0.]]))

    def test_drift_without_flip(self):
        with self.assertRaises(AssertionError):
            verify(np.array([[1., 0.]]), np.array([[2., 0.]]))
