import unittest, json
from pathlib import Path
import reconstruct as r
import reader_check as c


class Retrieval(unittest.TestCase):
    def test_ties(self):
        ranks = r.select("test", ["x"] * 10, r.np.zeros(10))
        for name, a in ranks.items():
            self.assertEqual(
                a.tolist(), list(range(5, 10) if name == "recent" else range(5))
            )

    def test_groups(self):
        data = [(f"q {i}", [str(i)], 0, "") for i in range(3)]
        self.assertEqual(r.cluster(data, r.np.zeros((3, 101, 3)))[0], [0] * 3)

    def test_panel(self):
        read = lambda k: json.loads(Path(__file__).with_name(k + ".json").read_text())
        rows = read("downstream")
        for x in rows:
            self.assertTrue(all(x[k] in (0, 1) for k in ["hit", "unknown", "exact"]))
            self.assertLessEqual(x["unknown"] + x["exact"], 1)
        for a in read("semantic").values():
            self.assertEqual(len(c.stats(rows, a["labels"])), 12)
        with self.assertRaises(ValueError):
            c.stats(rows[:-1], [])
