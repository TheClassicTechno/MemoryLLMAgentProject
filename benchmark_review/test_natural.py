import unittest
from natural import sample
from analyze import read, HERE


def make(final="north"):
    turns = []
    for j in range(6):
        turns.append(
            dict(
                speaker="USER",
                utterance="north" if j == 0 else "a reply",
                frames=[dict(state=dict(slot_values={"hotel-area": [final]}))],
            )
        )
    return dict(dialogue_id="example", turns=turns)


class Study(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(sample(make())[2], [0])
        self.assertIsNone(sample(make("west")))
        d = make()
        d["turns"][0]["speaker"] = "SYSTEM"
        self.assertIsNone(sample(d))

    def test_time(self):
        d = make()
        d["turns"][0]["frames"][0]["state"]["slot_values"]["hotel-area"] = ["west"]
        self.assertIsNone(sample(d))

    def test_stale(self):
        rows = read(HERE / "synthetic_scores.json")
        errors = [
            r
            for r in rows
            if r["method"] == "dense" and r["k"] == 50 and r["i"] % 2 and not r["exact"]
        ]
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(r["stale"] and r["prior"] and not r["hit"] for r in errors))
        self.assertEqual(sum(r["stale"] for r in rows), 3)

    def test_external_counts(self):
        r = read(HERE / "natural_counts.json")
        self.assertEqual((r["total"], r["n"]), (1000, 763))
        a, b = r["counts"], r["shared"]
        self.assertEqual(a["full_dense"] - b["full_dense"], 282)
        self.assertEqual(a["full_available"] - a["last4_available"], 442)
        for m in ("dense", "recent", "bm25", "fusion"):
            self.assertEqual(a["last4_" + m], b["last4_" + m])
            self.assertLessEqual(b["full_" + m], a["last4_available"])


class Domains(unittest.TestCase):
    def test_deletion(self):
        from domain_review import summarize

        x = summarize(dict(one=[(1, 0, False)], two=[(0, 1, True)]))
        self.assertEqual(x["all"]["matched"], [0, 1])
        self.assertEqual(x["two"]["overall"], [1, 0])
        data = read(HERE / "domain.json")
        self.assertEqual(sum(data["all"]["n"] - v["n"] for v in data.values()), 763)
        for v in data.values():
            self.assertGreater(*v["overall"])
            self.assertLess(*v["matched"])
