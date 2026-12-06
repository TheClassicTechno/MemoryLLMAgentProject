"""Invariant tests for the bounded-memory harness (neurips_experiments/study.py).

Run from the repo root (no extra dependencies; pytest also works if you have it):

    python -m unittest discover -s tests -v

What is checked, on the 5 retention x 5 selection grid under both query conditions:

  (a) recall <= retention rate in every cell (the ceiling, Eq. 1 of the paper);
  (b) every cell is scored on identical episode / question IDs (paired design);
  (c) the oracle selector's recall equals the retention rate (it picks the required fact
      whenever the fact is stored, and k_retrieval >= 1);
  (d) the fixed seed reproduces the headline numbers: 46.8% recall for recency retention +
      query (Jaccard) selection at K=5, and +15.5 pp for query awareness at matched access.

Each invariant is checked twice: on cells recomputed here from the seed, and on the
committed results/neurips/per_question_records.jsonl, so a hand-edited or stale result
file is caught too.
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
COMMITTED_SUMMARY = ROOT / "results" / "neurips" / "study_results.json"


def _cell_key(r):
    return (r["informative"], r["retention"], r["selection"])


class FreshGrid(unittest.TestCase):
    """The full grid, recomputed from the harness with the pre-registered seed."""

    @classmethod
    def setUpClass(cls):
        cls.episodes = study.generate_episode_set(
            study.N_EPISODES, study.SEED, distractor_density=study.DISTRACTOR_DENSITY
        )
        cls.cells = {}
        for informative in (True, False):
            for ret in study.RETENTION_RULES:
                for sel in study.SELECTION_RULES:
                    cls.cells[(informative, ret, sel)] = study.run_cell(
                        cls.episodes, ret, sel, informative, study.K_MEMORY,
                        study.K_RETRIEVAL, study.DISTRACTOR_DENSITY, study.SEED,
                    )

    def cell(self, ret, sel, informative=True):
        return self.cells[(informative, ret, sel)]

    def test_grid_is_complete(self):
        # 5 retention x 5 selection x 2 query conditions. If the cached embeddings are
        # missing, study.py silently drops "dense", so make that a loud failure here.
        self.assertIn("dense", study.SELECTION_RULES)
        self.assertEqual(len(self.cells), 5 * 5 * 2)
        for recs in self.cells.values():
            self.assertEqual(len(recs), study.N_EPISODES * 2)

    def test_a_recall_never_exceeds_retention(self):
        for key, recs in self.cells.items():
            for r in recs:
                self.assertLessEqual(r.recalled, r.retained, msg=f"{key} {r.episode_id}/{r.question_id}")
            self.assertLessEqual(
                study.mean_rate(recs, "recalled"), study.mean_rate(recs, "retained") + 1e-12, msg=str(key)
            )

    def test_b_all_cells_use_identical_episode_ids(self):
        ids = lambda recs: [(r.episode_id, r.question_id, r.required_fact_id) for r in recs]
        reference = ids(next(iter(self.cells.values())))
        self.assertEqual({e for e, _, _ in reference}, set(range(study.N_EPISODES)))
        for key, recs in self.cells.items():
            self.assertEqual(ids(recs), reference, msg=f"cell {key} is on different episodes/questions")

    def test_c_oracle_selection_equals_retention_rate(self):
        for informative in (True, False):
            for ret in study.RETENTION_RULES:
                recs = self.cell(ret, "oracle", informative)
                self.assertEqual([r.recalled for r in recs], [r.retained for r in recs], msg=f"{ret}")
                self.assertEqual(study.mean_rate(recs, "recalled"), study.mean_rate(recs, "retained"))

    def test_d_fixed_seed_reproduces_headline_numbers(self):
        self.assertEqual(study.SEED, 20260829)
        self.assertEqual((study.K_MEMORY, study.K_RETRIEVAL), (5, 3))
        recency_jaccard = self.cell("recency", "jaccard")
        recency_recency = self.cell("recency", "recency")

        # 46.8%: K=5 recency retention + query (Jaccard) selection.
        self.assertEqual(round(100 * study.mean_rate(recency_jaccard), 1), 46.8)

        # +15.5 pp: query awareness with access held fixed (same recency buffer).
        diff, lo, hi = study.paired_bootstrap_diff(recency_jaccard, recency_recency)
        self.assertEqual(round(100 * diff, 1), 15.5)
        self.assertEqual((round(100 * lo, 1), round(100 * hi, 1)), (12.8, 18.2))

    def test_d_matches_committed_study_results(self):
        committed = json.loads(COMMITTED_SUMMARY.read_text())
        matrix = committed["retention_selection_matrix"]
        for informative in (True, False):
            cond = "informative" if informative else "uninformative"
            for ret in study.RETENTION_RULES:
                for sel in study.SELECTION_RULES:
                    recs = self.cell(ret, sel, informative)
                    c = matrix[cond][ret][sel]
                    self.assertAlmostEqual(study.mean_rate(recs, "recalled"), c["recall"], places=12)
                    self.assertAlmostEqual(study.mean_rate(recs, "retained"), c["retention_rate"], places=12)


class CommittedRecords(unittest.TestCase):
    """The same invariants on the committed per-question records (no recomputation)."""

    @classmethod
    def setUpClass(cls):
        cls.cells = {}
        with COMMITTED_RECORDS.open() as fh:
            for line in fh:
                r = json.loads(line)
                cls.cells.setdefault(_cell_key(r), []).append(r)

    def test_grid_is_complete(self):
        self.assertEqual(len(self.cells), 5 * 5 * 2)

    def test_a_recall_never_exceeds_retention(self):
        for key, recs in self.cells.items():
            for r in recs:
                self.assertLessEqual(r["recalled"], r["retained"], msg=f"{key} {r['episode_id']}")

    def test_b_all_cells_use_identical_episode_ids(self):
        ids = lambda recs: [(r["episode_id"], r["question_id"], r["required_fact_id"]) for r in recs]
        reference = ids(next(iter(self.cells.values())))
        self.assertEqual({e for e, _, _ in reference}, set(range(study.N_EPISODES)))
        for key, recs in self.cells.items():
            self.assertEqual(ids(recs), reference, msg=f"cell {key} is on different episodes/questions")

    def test_c_oracle_selection_equals_retention_rate(self):
        for (_, ret, sel), recs in self.cells.items():
            if sel == "oracle":
                self.assertEqual([r["recalled"] for r in recs], [r["retained"] for r in recs], msg=ret)


if __name__ == "__main__":
    unittest.main()
