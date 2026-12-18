import unittest

from fastapi.testclient import TestClient
import numpy as np

from api import app
from stereo import score

client = TestClient(app)
url = "/disparity?width=192&height=80"


class StereoTests(unittest.TestCase):
    def test_known_shift_over_http(self):
        left = np.random.default_rng(42).integers(256, size=(80, 192), dtype="uint8")
        right = np.roll(left, -12, axis=1)
        for method in ("bm", "sgbm"):
            response = client.post(url + "&method=" + method, content=left.tobytes() + right.tobytes())
            self.assertEqual(response.status_code, 200)
            result = np.frombuffer(response.content, dtype="<f4").reshape(left.shape)
            self.assertGreater((abs(result[12:-12, 80:-15] - 12) < 0.5).mean(), 0.98)

    def test_reject_bad_payloads(self):
        self.assertEqual(client.post(url, content=b"x").status_code, 400)
        self.assertEqual(client.post(url, content=bytes(192 * 160 + 1)).status_code, 413)
        self.assertEqual(client.post(url + "&method=unknown").status_code, 422)

    def test_missing_predictions_count_as_failures(self):
        metrics = score(np.array([2., np.nan, 4., 7.]), np.array([0., 1., 1., np.nan]))
        self.assertAlmostEqual(metrics["failure"], 2 / 3)
        self.assertEqual(metrics["mae"], 2.5)

    def test_no_predictions(self):
        metrics = score(np.array([np.nan]), np.array([3.]))
        self.assertIsNone(metrics["mae"])
        self.assertEqual(metrics["failure"], 1)

    def test_no_reference(self):
        with self.assertRaises(ValueError):
            score(np.ones(1), np.array([np.nan]))
