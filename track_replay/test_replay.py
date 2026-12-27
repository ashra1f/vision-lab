import unittest

import numpy as np

from benchmark import associate, evaluate, fit_gain, observed, windows


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.frames = {0: {7: (0, 0), 9: (4, 0)},
                       5: {7: (1, 0), 9: (3, 0)},
                       15: {7: (3, 0), 9: (1, 0)}}

    def test_extrapolations_and_nulls(self):
        row = dict(player_id=7, x=0., y=1., is_detected=True)
        self.assertEqual(observed([row, dict(row, player_id=8, is_detected=False),
                                   dict(row, player_id=9, x=None)]), {7: (0., 1.)})

    def test_gap_is_hidden(self):
        self.frames[9] = {7: (999, 999)}
        self.assertEqual(fit_gain(windows(self.frames, 10)), 1.)

    def test_two_players_required_at_all_three_times(self):
        del self.frames[0][9]
        self.assertEqual(list(windows(self.frames, 10)), [])

    def test_assignment_is_bijective(self):
        np.testing.assert_array_equal(associate([[0, 0], [1, 0]], [[4, 0], [0, 0]]), [1, 0])
        with self.assertRaises(ValueError):
            associate([[0, 0]], [[4, 0], [0, 0]])

    def test_crossing(self):
        scores = evaluate({1: self.frames, 2: self.frames}, 10)
        self.assertEqual(scores["models"]["Last position"]["wrong"], 2)
        self.assertEqual(scores["models"]["Fitted motion"]["wrong"], 0)

    def test_second_half_cannot_change_gain(self):
        test = self.frames.copy()
        test[15] = test[5]
        scores = evaluate({1: self.frames, 2: test}, 10)
        self.assertEqual(scores["gain"], 1.)
        self.assertEqual(sum(r["wrong"] for r in scores["spacing"]), 2)
        self.assertEqual(scores["example"]["assignment"], [1, 0])
