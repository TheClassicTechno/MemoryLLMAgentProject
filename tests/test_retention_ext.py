"""Tests for neurips_experiments/retention_ext.py.

    python -m unittest discover -s tests -v

  (a) frequency_fast returns exactly study.retain("frequency", ...) on the synthetic episodes,
      on random tie-heavy streams, and on LoCoMo conversations if data/locomo is present;
  (b) future_oracle respects the budget, keeps every needed item when they fit, and is exactly
      optimal (vs. brute force) when each query needs one item, as on LoCoMo;
  (c) oracle_select_multi exposes every retained required item when they fit in k.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import study  # noqa: E402
import retention_ext as rx  # noqa: E402


@dataclass
class Item:
    fact_id: int
    content: str
    timestamp: int
    fact_type: str = "turn"


def random_stream(rng, n, vocab=6, maxlen=4):
    words = [f"w{i}" for i in range(vocab)]
    return [Item(i, " ".join(rng.choice(words) for _ in range(rng.randint(1, maxlen))), i)
            for i in range(n)]


def ids(xs):
    return [x.fact_id for x in xs]


class FrequencyFastIsExact(unittest.TestCase):
    def test_synthetic_episodes(self):
        eps = study.generate_episode_set(study.N_EPISODES, study.SEED,
                                         distractor_density=study.DISTRACTOR_DENSITY)
        for k in (2, 3, 5, 10, 20):
            for ep in eps:
                want = study.retain("frequency", ep.facts, k, random.Random(0))
                self.assertEqual(ids(rx.frequency_fast(ep.facts, k)), ids(want))

    def test_random_tie_heavy_streams(self):
        rng = random.Random(7)
        for _ in range(400):
            s = random_stream(rng, rng.randint(1, 60), vocab=rng.randint(2, 12))
            k = rng.randint(1, 15)
            want = study.retain("frequency", s, k, random.Random(0))
            self.assertEqual(ids(rx.frequency_fast(s, k)), ids(want))

    def test_locomo_if_present(self):
        path = ROOT / "data" / "locomo" / "locomo10.json"
        if not path.exists():
            self.skipTest("data/locomo/locomo10.json not present")
        import locomo_stream_study as ls
        convs, _ = ls.build(json.loads(path.read_text()))
        for c in convs[:3]:
            for k in (25, 100):
                want = study.retain("frequency", c["turns"], k, random.Random(0))
                self.assertEqual(ids(rx.frequency_fast(c["turns"], k)), ids(want))


class FutureOracle(unittest.TestCase):
    def test_budget_and_full_coverage_when_it_fits(self):
        rng = random.Random(3)
        for _ in range(300):
            s = random_stream(rng, rng.randint(5, 40))
            needed = [set(rng.sample(range(len(s)), rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
            k = rng.randint(1, 20)
            out = set(ids(rx.future_oracle(s, k, needed)))
            self.assertLessEqual(len(out), k)
            if len(set().union(*needed)) <= k:
                self.assertTrue(all(q <= out for q in needed))

    def test_optimal_for_single_item_queries(self):
        rng = random.Random(11)
        for _ in range(200):
            n = rng.randint(3, 10)
            s = random_stream(rng, n)
            needed = [{rng.randrange(n)} for _ in range(rng.randint(1, 12))]
            k = rng.randint(1, n)
            got = sum(q <= set(ids(rx.future_oracle(s, k, needed))) for q in needed)
            best = max(sum(q <= set(c) for q in needed) for c in itertools.combinations(range(n), k))
            self.assertEqual(got, best)

    def test_synthetic_is_full_at_every_budget(self):
        eps = study.generate_episode_set(50, study.SEED, distractor_density=study.DISTRACTOR_DENSITY)
        for k in (2, 3, 5, 10, 20):
            for ep in eps:
                needed = [{q.required_fact_id} for q in ep.questions]
                kept = set(ids(rx.future_oracle(ep.facts, k, needed)))
                self.assertTrue(all(q <= kept for q in needed))


class OracleSelectMulti(unittest.TestCase):
    def test_exposes_all_retained_required(self):
        rng = random.Random(5)
        for _ in range(300):
            s = random_stream(rng, rng.randint(1, 30))
            req = set(rng.sample(range(len(s)), min(len(s), rng.randint(1, 5))))
            k = rng.randint(len(req), len(req) + 5)
            out = set(ids(rx.oracle_select_multi(s, req, k)))
            self.assertLessEqual(len(out), k)
            self.assertTrue(req <= out)


if __name__ == "__main__":
    unittest.main()
