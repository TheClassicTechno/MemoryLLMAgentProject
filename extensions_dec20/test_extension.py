import unittest, json, hashlib, os
from pathlib import Path
import numpy as np, transfer as memory


def read(f):
    return json.loads(Path(f).read_text())


class Tests(unittest.TestCase):
    def test_top5(self):
        self.assertEqual(memory.hits(np.arange(100.0), 95), [1, 1, 1])
        self.assertEqual(memory.hits(-np.arange(100.0), 0), [1, 0, 0])
        self.assertEqual(memory.hits(-np.arange(100.0), 51), [0, 1, 0])

    @unittest.skipUnless(os.environ.get("CONVO_INPUT"), "download required")
    def test_people(self):
        raw = list(memory.cases(os.environ["CONVO_INPUT"]))
        self.assertEqual(len(set(q for q, _, _, _ in raw)), 86)
        for q, m, i, g in raw:
            self.assertTrue(len(m) == 100 and 0 <= i < 100)

    @unittest.skipUnless(os.environ.get("CONVO_INPUT"), "download required")
    def test_hits(self):
        a = read("memory_checked.json")
        self.assertEqual(len(a), 86)
        for (_, pos, full, bounded, recent), (q, m, i, g) in zip(
            a, memory.cases(os.environ["CONVO_INPUT"])
        ):
            self.assertEqual(_, hashlib.sha256(q.encode()).hexdigest())
            self.assertEqual(pos, i)
            self.assertEqual(recent, int(pos >= 95))
            if pos < 50:
                self.assertFalse(bounded)
            elif full:
                self.assertTrue(bounded)

    def test_paired(self):
        from summarize import summarize
        from scipy.stats import bootstrap

        a = read("memory_checked.json")
        x = summarize(a)
        self.assertEqual(x["full"] - x["bounded"], x["only_full"] - x["only_bounded"])
        diff = np.array([100 * (r[2] - r[3]) for r in a])
        ci = bootstrap(
            (diff,),
            np.mean,
            n_resamples=20000,
            rng=np.random.default_rng(20261220),
            method="percentile",
        ).confidence_interval
        np.testing.assert_allclose(ci, x["interval_pp"])

    def test_paper_counts(self):
        rows = read("transfer.json")
        self.assertEqual(len(rows), 86)
        for metric, expected in [
            ("dense", [24, 44, 59, 83]),
            ("lexical", [24, 40, 52, 71]),
        ]:
            self.assertEqual(
                [sum(r[metric + str(k)] for r in rows) for k in (25, 50, 75, 100)],
                expected,
            )
        self.assertEqual(sum(r["exact50"] for r in rows), 5)
        self.assertEqual(sum(r["exact100"] for r in rows), 12)
        for r, (_, i, f, b, _) in zip(rows, read("memory_checked.json")):
            self.assertEqual((r["position"], r["dense100"], r["dense50"]), (i, f, b))
            self.assertGreaterEqual(r["exact100"], r["exact50"])
            if r["exact100"] > r["exact50"]:
                self.assertLess(i, 50)

    def test_ranking(self):
        scores = np.zeros(100)
        self.assertEqual(memory.rank(scores, 25), list(range(75, 80)))
        self.assertEqual(memory.words("Room 13!"), ["room", "13"])
