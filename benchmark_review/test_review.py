import unittest
from synthetic import *
from analyze import report, paired, read
from rebuild import validate


class Benchmark(unittest.TestCase):
    def test_disjoint(self):
        rows = list(generate())
        self.assertEqual(rows, list(generate()))
        self.assertEqual(len(rows), 200)
        self.assertEqual(len(set(m for h in rows for m in h["messages"])), 10000)
        self.assertEqual(len(set(h["question"] for h in rows)), 200)
        self.assertEqual(len(set(h["gold"] for h in rows)), 200)
        for f in range(20):
            subset = [h for h in rows if h["family"] == f]
            self.assertEqual(len(subset), 10)
            self.assertEqual(len(set(h["fold"] for h in subset)), 1)
            self.assertEqual(sum(h["updated"] for h in subset), 5)

    def test_latest_fact(self):
        import re

        seen = set()
        for h in generate():
            # Reconstruct each random identifier and value from the template.
            prefix, middle, end = re.split(r"\{\}", patterns[h["family"]][0])
            bindings = {}
            for j, m in enumerate(h["messages"]):
                key, value = m[len(prefix) : len(m) - len(end)].split(middle)
                self.assertNotIn(key, seen)
                bindings[key] = (j, value)
            seen.update(bindings)
            targets = [k for k in bindings if k in h["question"]]
            self.assertEqual(len(targets), 1)
            self.assertEqual(bindings[targets[0]], (h["evidence"], h["gold"]))
            self.assertEqual(h["evidence"] >= 25, h["updated"])

    def test_weight(self):
        self.assertEqual(
            paired(np.array([1, 1, 1, -1]), [0, 0, 0, 1]), [0, -100, 100, -100, 100]
        )
        with self.assertRaises(ValueError):
            paired(np.array([0]), [0])

    def test_reconstruction_guard(self):
        with self.assertRaises(ValueError):
            validate(Path(__file__).parent, Path("bad"))

    def test_saved_scores(self):
        path = Path(__file__).parent
        scores = read(path / "synthetic_scores.json")
        self.assertEqual(len(scores), 1600)
        for r in scores:
            if r["k"] == 25 and r["i"] % 2 == 0:
                self.assertEqual(r["hit"], 0)
            self.assertLessEqual(r["exact"] + r["unknown"], 1)
        self.assertEqual(report(), read(path / "results.json"))
