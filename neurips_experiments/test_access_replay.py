"""Check the paired populations before attributing recall differences."""
from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
CELLS = (("keep_all","dense"), ("recency","dense"), ("keep_all","recency"), ("recency","recency"))


def paired(rows):
    groups = {c:{} for c in CELLS}
    for r in rows:
        key = (r["retention_rule"], r["selection"])
        if r["K"] != 50 or key not in groups:
            continue
        if r["qid"] in groups[key] or r["rec_all"] not in (0, 1):
            raise ValueError("Duplicate question or invalid recall")
        groups[key][r["qid"]] = r["rec_all"]
    if not groups[CELLS[0]] or any(g.keys() != groups[CELLS[0]].keys() for g in groups.values()):
        raise ValueError("Unpaired question sets")
    return list(groups.values())


class TestAccess(unittest.TestCase):
    def test_replay(self):
        with (ROOT / "results/extensions/longmemeval_stream_records.jsonl").open() as f:
            cells = paired(map(json.loads, f))
        self.assertEqual(len(cells[0]), 470)
        a,b,c,d = [sum(x.values()) for x in cells]
        self.assertEqual((a,b,c,d), (157,20,1,1))
        self.assertEqual(cells[2],cells[3])
        self.assertEqual([round(x*100/470,1) for x in (a-d,b-d,(a-b+c-d)/2,(a-c+b-d)/2)], [33.2,4.0,14.6,18.6])

    def test_bad_pairing(self):
        rows = [dict(K=50, qid="one", retention_rule=r, selection=s, rec_all=1) for r,s in CELLS]
        for bad in [rows[:-1], rows+rows[:1], rows[:-1]+[dict(rows[-1],qid="two")]]:
            with self.assertRaises(ValueError):
                paired(bad)


if __name__ == "__main__":
    unittest.main()
