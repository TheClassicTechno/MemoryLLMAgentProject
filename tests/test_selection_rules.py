"""Tests for the selection rules in neurips_experiments/study.py.

Run from the repo root (standard library only; pytest also works if you have it):

    python -m unittest discover -s tests -v

ExistingRulesUnchanged
    Every selection rule that existed before Task 3 (random, recency, jaccard, dense,
    oracle) is recomputed from the fixed seed and compared, question by question, with
    results/neurips/per_question_records.jsonl. That file was committed before the Task 3
    rules were added, so it is an independent record of the old behaviour: if adding a
    rule changes what an old rule retains or selects, this fails.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import study  # noqa: E402

COMMITTED_RECORDS = ROOT / "results" / "neurips" / "per_question_records.jsonl"

# The rules that existed before Task 3. Listed here, not read from study.SELECTION_RULES,
# so that adding a rule to the harness cannot silently shrink or grow what this checks.
EXISTING_RULES = ["random", "recency", "jaccard", "dense", "oracle"]


class ExistingRulesUnchanged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.committed = {}
        with open(COMMITTED_RECORDS) as f:
            for line in f:
                r = json.loads(line)
                key = (r["informative"], r["retention"], r["selection"])
                cls.committed.setdefault(key, []).append(r)
        cls.episodes = study.generate_episode_set(
            study.N_EPISODES, study.SEED, distractor_density=study.DISTRACTOR_DENSITY
        )

    def test_committed_records_cover_every_existing_cell(self):
        expected = {
            (informative, ret, sel)
            for informative in (True, False)
            for ret in study.RETENTION_RULES
            for sel in EXISTING_RULES
        }
        self.assertEqual(set(self.committed), expected)

    def test_existing_rules_reproduce_committed_records_exactly(self):
        fields = ("episode_id", "question_id", "required_fact_id", "retained_ids",
                  "selected_ids", "retained", "recalled", "delay")
        for (informative, ret, sel), old in sorted(self.committed.items()):
            with self.subTest(informative=informative, retention=ret, selection=sel):
                new = study.run_cell(
                    self.episodes, ret, sel, informative, study.K_MEMORY,
                    study.K_RETRIEVAL, study.DISTRACTOR_DENSITY, study.SEED,
                )
                self.assertEqual(len(new), len(old))
                for n, o in zip(new, old):
                    self.assertEqual(
                        tuple(getattr(n, f) for f in fields), tuple(o[f] for f in fields)
                    )


if __name__ == "__main__":
    unittest.main()
