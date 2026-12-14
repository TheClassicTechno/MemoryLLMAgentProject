"""Tests for neurips_experiments/learned_retention.py and the fixed split.

    python -m unittest discover -s tests -v

  (a) every rule is called with (turns, K) only: no question or evidence argument;
  (b) top-K by a fixed score equals the online evict-lowest rule, ties to the more recent turn;
  (c) user_recency keeps the most recent user turns and fills with recent assistant turns;
  (d) the committed split is disjoint, covers 470 questions, and test_clean/test_strict lie in test.
"""
from __future__ import annotations

import inspect
import json
import random
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import learned_retention as lr  # noqa: E402


@dataclass
class T:
    fact_id: int
    content: str
    timestamp: int
    fact_type: str = "turn"


def stream(roles):
    return [T(i, f"{r}: m{i}", i) for i, r in enumerate(roles)]


class TestQueryBlind(unittest.TestCase):
    def test_signatures_have_no_query_or_evidence(self):
        rule = lr.ScoreRule(lambda turns: np.zeros(len(turns)), "zero")
        for fn in (lr.user_recency, lr.topk_by_score, lr.online_evict, rule.__call__):
            params = set(inspect.signature(fn).parameters)
            self.assertFalse(params & {"query", "question", "evidence", "needed"}, (fn, params))


class TestOnlineEquivalence(unittest.TestCase):
    def test_topk_equals_online_evict(self):
        rng = random.Random(0)
        for _ in range(300):
            n, K = rng.randint(1, 40), rng.randint(1, 12)
            turns = stream(["user"] * n)
            scores = [rng.choice([0.0, 0.5, 1.0, rng.random()]) for _ in range(n)]  # many ties
            a = [t.fact_id for t in lr.topk_by_score(turns, scores, K)]
            b = [t.fact_id for t in lr.online_evict(turns, scores, K)]
            self.assertEqual(a, b)
            self.assertLessEqual(len(a), K)


class TestUserRecency(unittest.TestCase):
    def test_prefers_recent_user_then_recent_assistant(self):
        turns = stream(["user", "assistant", "user", "assistant", "assistant", "user"])
        self.assertEqual([t.fact_id for t in lr.user_recency(turns, 2)], [2, 5])
        self.assertEqual([t.fact_id for t in lr.user_recency(turns, 4)], [0, 2, 4, 5])


class TestSplit(unittest.TestCase):
    def test_split_disjoint_and_complete(self):
        p = ROOT / "results" / "learned" / "longmemeval_split.json"
        if not p.exists():
            self.skipTest("split not generated")
        s = json.loads(p.read_text())
        parts = [set(s[k]) for k in ("train", "validation", "test")]
        self.assertEqual(sum(map(len, parts)), 470)
        self.assertEqual(len(set().union(*parts)), 470)
        self.assertTrue(set(s["test_clean"]) <= parts[2])
        self.assertTrue(set(s["test_strict"]) <= set(s["test_clean"]))


if __name__ == "__main__":
    unittest.main()
