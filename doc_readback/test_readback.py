import unittest

import numpy as np

from benchmark import edits, label, counts
from readback import consensus, correction, order_id, prepare, recognize, rotate


class OCRTests(unittest.TestCase):
    def test_windows_and_unix_lines_keep_leading_zero(self):
        for newline in ("\r\n", "\n", "\r"):
            text = newline.join([" Order 0123456789 ", "Batch 12345"])
            self.assertEqual(order_id(text), "0123456789")

    def test_ambiguous_and_partial_ids(self):
        for text in ("Order 123", "Order 123456789O", "Order 12345678901",
                     "Order 1234567890\nOrder 0000000000", "Batch 1234567890"):
            self.assertIsNone(order_id(text))

    def test_agreement(self):
        text = "Order 0123456789"
        self.assertEqual(consensus(text, text), "0123456789")
        self.assertIsNone(consensus(text, "Order 0123456780"))
        self.assertIsNone(consensus("", ""))

    def test_recover_skew(self):
        for angle in (-6, 5):
            _, applied = prepare(rotate(label(0)[0], angle, 246))
            self.assertAlmostEqual(applied, -angle, delta=.6)

    def test_blank_and_bad_input(self):
        self.assertEqual(correction(np.full((100, 100), 255, np.uint8)), 0)
        with self.assertRaises(ValueError):
            prepare(np.zeros((12, 12), np.uint8))

    def test_edits(self):
        self.assertEqual(edits("a  b", "a\r\nb"), 0)
        self.assertEqual(edits("kitten", "sitting"), 3)
        self.assertEqual(edits("abc", ""), 3)

    def test_wrong_and_missing_are_distinct(self):
        result = counts([dict(case="clean", status=s) for s in ("wrong", "missing", "exact")])
        self.assertEqual([result[k] for k in ("exact", "review", "wrong")], [1, 1, 1])

    def test_tesseract_batch_alignment(self):
        a, b = label(0), label(1)
        texts = recognize([a[0], np.full_like(a[0], 255), b[0]])
        self.assertEqual([order_id(t) for t in texts], [a[2], None, b[2]])
