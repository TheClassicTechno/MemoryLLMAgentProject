import unittest

import audit as a


class Audit(unittest.TestCase):
    def test_interaction(self):
        self.assertEqual(
            a.contrast(
                dict(full_dense=9, bounded_dense=5, full_recency=4, bounded_recency=3)
            ),
            3,
        )

    def test_weights(self):
        rows = [
            dict(cid=1, n_questions=1, access=1),
            dict(cid=2, n_questions=3, access=0),
        ]
        v = a.clustered(rows)
        self.assertEqual((v["pooled_pp"], v["equal_conversation_pp"]), (25, 50))
        self.assertEqual(v["omit_one_pp"], {"1": 0, "2": 100})
        with self.assertRaises(ValueError):
            a.clustered(rows * 2)

    def test_original(self):
        self.assertAlmostEqual(a.run()["locomo_K50"]["pooled_pp"], 44.0285204991)

    def test_factorial(self):
        v = a.run()
        self.assertEqual(set(v["longmemeval"]), {"25", "50", "100", "200"})
        self.assertAlmostEqual(v["longmemeval"]["50"]["interaction_pp"], 13700 / 470)
        self.assertEqual(v["synthetic"]["5"]["units"], 300)
