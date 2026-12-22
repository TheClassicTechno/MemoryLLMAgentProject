import json
from pathlib import Path
import unittest
import numpy as np
from replay import choose, diverse, evaluate, fused, power, prepare, rank


class TestReplay(unittest.TestCase):
    def test_truncate_tie_and_keep_all_labels(self):
        t = "2025/02/01 (Sat) "
        x = dict(question_date=t+"11:01", haystack_dates=[t+"11:02", t+"11:01", t+"11:01"],
                 haystack_sessions=[[dict(role="user", content=s, has_answer=True)]
                                    for s in ("later", "early", "tie")])
        text, labels, n, hashes = prepare(x)
        self.assertEqual(text, ["user: early", "user: tie", "user: later"])
        self.assertEqual((labels,n,len(hashes)), ({0,1,2},2,2))
        scores = evaluate(text[:n],labels,np.eye(2),"early",np.ones(2))
        self.assertEqual(sum(scores.values()),0)
        self.assertEqual(sum(evaluate([],labels,np.zeros((0,2)),"x",np.ones(2)).values()),0)

    def test_cutoff_changes_fifo(self):
        text = ["user: memory"] + ["user: help"]*50
        v = np.eye(51)
        self.assertFalse(evaluate(text,{0},v,"memory",v[0])["fifo_dense"])
        self.assertTrue(evaluate(text[:-1],{0},v[:-1],"memory",v[0])["fifo_dense"])

    def test_newest_ties_and_rrf(self):
        self.assertEqual(rank(np.ones(3)).tolist(),[3,2,1])
        a = np.array([1,2,3])
        self.assertEqual(fused(a,a[::-1]).tolist(),[2,3,1])
        with self.assertRaises(ValueError):
            rank(np.array([np.nan]))

    def test_query_blind_store(self):
        v = np.random.default_rng(45).normal(size=(80,4))
        keep = []
        for i in range(len(v)):
            keep.append(i)
            if len(keep)>6:
                score = lambda j: max(v[keep[j]] @ v[k] for k in keep[j+1:])
                del keep[max(range(6), key=score)]
        self.assertEqual(diverse(v,6),keep)
        self.assertEqual(diverse(np.ones((8,1)),3),[5,6,7])

    def test_no_shared_sessions(self):
        rows = [('a',{1,2}),('b',{2,3}),('c',{4})]
        a,b = choose(rows,"")
        self.assertTrue(a[1].isdisjoint(b[1]))

    def test_power_exact(self):
        # With eight discordances and alpha=.05/3, only all successes or all failures reject.
        self.assertAlmostEqual(power(8,.4,1),.7**8+.3**8)
        self.assertAlmostEqual(power(7,.2,.5),.5**7*(.7**7+.3**7))
        self.assertLessEqual(power(100,0),.05/3)

    def test_frozen_totals(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text())
        self.assertEqual(data['original']['full_dense_pp'],33.1915)
        self.assertNotIn("fifo_bm25_pp",data["original"])
        self.assertEqual(data["available"]["n"]+sum(data["losses"][k] for k in ("partial_loss","total_loss")),470)
        self.assertEqual(data["available"]["hits"],data["truncated"]["hits"])
        self.assertEqual(data["ranges_clean"]["fifo_dense_pp"],[-1.7241,14.0351])

    def test_paper_counts_and_ranges(self):
        root = Path(__file__).resolve().parent
        results = json.loads((root/"results.json").read_text())
        tex = (root.parent/"NAACL/submission/chronology.tex").read_text()
        counts = results["truncated"]["hits"]
        for label, method in {"BM25":"bm25", "Dense":"dense", "Rank fusion":"rrf", "Recency":"recent", "All evidence stored":"retained"}.items():
            values = [str(counts[s+"_"+method]) for s in ["full", "fifo", "diverse"]]
            self.assertIn(" & ".join([label]+values)+r"\\", tex)
        for v in results["ranges_available"]["fifo_dense_pp"]:
            self.assertIn(f"{v:+.2f}",tex)
        for n in [470,700]:
            self.assertIn(f"{100*results['design_power'][str(n)]:.0f}"+r"\%",tex)

    def test_malformed_input(self):
        with self.assertRaises(ValueError):
            prepare(dict(haystack_dates=["one"],haystack_sessions=[]))
        with self.assertRaises(ValueError):
            power(100, .2, .1)
