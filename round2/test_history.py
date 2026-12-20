import unittest, numpy as np
from history import counts


class Retrieval(unittest.TestCase):
    def test_recency(self):
        self.assertEqual(
            counts(np.arange(8), {1, 6}, 5), dict(any=1, all=0, retained=0)
        )

    def test_depth(self):
        self.assertEqual(
            counts(np.zeros(6), set(range(6)), 6), dict(any=1, all=0, retained=1)
        )

    def test_ties(self):
        self.assertEqual(counts(np.zeros(6), {0, 4}, 6)["all"], 1)
