import unittest

import numpy as np

from partial import assign, choose, counts, metrics, rival_margin, scenes


class PartialTests(unittest.TestCase):
    def test_arrival_and_departure(self):
        old = {1: (1, 0), 2: (2, 0)}
        end = {2: (2, 1), 3: (3, 0)}
        s, = scenes({0: old, 5: old, 15: end})
        self.assertEqual(s.truth[0], -1)
        np.testing.assert_array_equal(s.end[s.truth[1]], end[2])
        self.assertEqual(len(s.end), 2)

    def test_all_missing(self):
        for limit in [None, -1.]:
            np.testing.assert_array_equal(assign(np.empty((2, 0)), limit), [-1, -1])

    def test_skip_is_part_of_optimization(self):
        scores = np.array([[-1., -4.], [-3., -20.]])
        np.testing.assert_array_equal(assign(scores, None), [1, 0])
        np.testing.assert_array_equal(assign(scores, -2.), [0, -1])

    def test_one_endpoint_cannot_be_reused(self):
        np.testing.assert_array_equal(assign(np.array([[.9], [.7]]), 0.), [0, -1])

    def test_ties_and_no_alternative(self):
        np.testing.assert_array_equal(rival_margin(np.array([[1., 1., 4.]])), [[0., 0., -3.]])
        np.testing.assert_array_equal(rival_margin(np.array([[3.]])), [[10.]])

    def test_swap_counts_against_both_metrics(self):
        result = metrics(counts(np.array([0, 1, -1, 3, -1]), np.array([0, 2, 1, -1, -1])))
        self.assertAlmostEqual(result["precision"], 1/3)
        self.assertAlmostEqual(result["recall"], 1/3)

    def test_validation_constraint(self):
        good = dict(precision=.98, recall=.8)
        bad = dict(precision=.96, recall=1.)
        self.assertEqual(choose([good, bad]), good)
        with self.assertRaises(ValueError):
            choose([bad])
