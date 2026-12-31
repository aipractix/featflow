import unittest
import numpy as np
from featflow import retrieve


class RetrievalTests(unittest.TestCase):
    def test_cross_modal(self):
        ids, scores = retrieve([[0, 2], [1, 0]], [[3, 0], [0, 1], [0, 2]], k=2, batch_size=1)
        np.testing.assert_array_equal(ids, [[1, 2], [0, 1]])
        np.testing.assert_allclose(scores, [[1, 1], [1, 0]])

    def test_invalid(self):
        for bad in ([], [[0, 0]], [[1]], [[np.nan, 2]]):
            with self.assertRaises(ValueError):
                retrieve(bad, [[1, 0]])
