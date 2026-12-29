import unittest
import numpy as np
from featflow import compare


class CompareTests(unittest.TestCase):
    x = np.array([[1, 0], [1, .1], [0, 1], [.1, 1]])
    y = [0, 0, 1, 1]

    def test_scale(self):
        r = compare(self.x, self.x * 3, self.y, batch_size=1)
        self.assertAlmostEqual(r["min_cosine"], 1)
        self.assertEqual(r["top1_agreement"], 1)

    def test_swap(self):
        r = compare(self.x, self.x[[0, 2, 1, 3]], self.y)
        self.assertEqual(r["reference_recall_at_1"], 1)
        self.assertEqual(r["candidate_recall_at_1"], 0)

    def test_singletons(self):
        self.assertEqual(compare(self.x, self.x, [0, 0, 1, 2])["eligible_queries"], 2)

    def test_invalid(self):
        for bad in (self.x[:2], self.x * 0, self.x * np.nan):
            with self.assertRaises(ValueError):
                compare(self.x, bad, self.y)
