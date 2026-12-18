"""Tests for the Task 2 human audit: human_audit_freeze.py and locomo_human_audit.py.

    python -m unittest discover -s tests -v

  (a) the freeze normalization: labels lower-cased, comments dropped, only "borderline:" counts as
      a borderline flag; note_ids ":" -> ";" and empty entries dropped, order kept;
  (b) the committed label-only files: 80 items M001-M080, only the label-only columns, yes/no
      labels, note_ids exactly for the yes items, tags from the fixed set (no dataset text);
  (c) Cohen's kappa on hand-checked cases;
  (d) the scoring code reproduces the committed model-audit coverage and both of its CIs
      (locomo_judge_audit.json, locomo_judge_audit_cluster.json), so definitions, weights and
      bootstrap match the existing audit;
  (e) the committed results/naacl/locomo_human_audit.json equals a fresh recomputation.
"""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))

import human_audit_freeze as fz  # noqa: E402
import locomo_human_audit as ha  # noqa: E402

RES = ROOT / "results" / "naacl"


class FreezeNormalization(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(fz.normalize_label("Yes"), ("yes", False, False))
        self.assertEqual(fz.normalize_label("no"), ("no", False, False))
        self.assertEqual(fz.normalize_label("No (a reason)"), ("no", False, True))
        self.assertEqual(fz.normalize_label("no (borderline: unsure)"), ("no", True, True))
        with self.assertRaises(ValueError):
            fz.normalize_label("maybe")

    def test_note_ids(self):
        self.assertEqual(fz.normalize_note_ids("5:4;6;7"), "5;4;6;7")
        self.assertEqual(fz.normalize_note_ids("1;"), "1")
        self.assertEqual(fz.normalize_note_ids("5;4;6;"), "5;4;6")
        self.assertEqual(fz.normalize_note_ids("15;14;13"), "15;14;13")
        self.assertEqual(fz.normalize_note_ids(""), "")
        with self.assertRaises(ValueError):
            fz.normalize_note_ids("3a")


class FrozenLabelFiles(unittest.TestCase):
    ALLOWED_TAGS = {""} | {t for tags in fz.TAGS.values() for t in tags.values()}

    def test_files(self):
        for a in ha.ANNOTATORS:
            with open(RES / "human_audit" / f"labels_annotator_{a}.csv", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, fz.FIELDS)
                rows = list(reader)
            self.assertEqual([r["item"] for r in rows], fz.ITEMS)
            for r in rows:
                self.assertIn(r["label"], ("yes", "no"))
                self.assertIn(r["borderline"], ("true", "false"))
                self.assertEqual(r["label"] == "yes", bool(r["note_ids"]), r["item"])
                self.assertRegex(r["note_ids"], r"^(\d+(;\d+)*)?$")
                self.assertEqual(r["note_ids"], fz.normalize_note_ids(r["note_ids_raw"]))
                self.assertIn(r["tag"], self.ALLOWED_TAGS)
                self.assertEqual(r["tag"], fz.TAGS[a].get(r["item"], ""))

    def test_no_annotator_identity_columns(self):
        # Every cell is limited to labels, ids or fixed tags (test_files), so the only way a
        # name or initials could appear is through an extra column.
        for a in ha.ANNOTATORS:
            with open(RES / "human_audit" / f"labels_annotator_{a}.csv", newline="") as f:
                fields = csv.DictReader(f).fieldnames
            self.assertNotIn("annotator_initials", fields)
            for col in fields:
                for word in ("annotator", "initial", "name"):
                    self.assertNotIn(word, col.lower(), col)


class Kappa(unittest.TestCase):
    @staticmethod
    def rows(pairs):
        return [{"a": a, "b": b} for a, b in pairs]

    def test_perfect(self):
        self.assertAlmostEqual(ha.cohen_kappa(self.rows([(1, 1), (0, 0), (1, 1), (0, 0)]), "a", "b"), 1.0)

    def test_chance(self):
        # Independent 50/50 raters: po = pe = 0.5.
        self.assertAlmostEqual(ha.cohen_kappa(self.rows([(1, 1), (1, 0), (0, 1), (0, 0)]), "a", "b"), 0.0)

    def test_textbook(self):
        # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: po 0.7, pe 0.5 -> kappa 0.4.
        xs = self.rows([(1, 1)] * 20 + [(1, 0)] * 5 + [(0, 1)] * 10 + [(0, 0)] * 15)
        self.assertAlmostEqual(ha.cohen_kappa(xs, "a", "b"), 0.4)

    def test_undefined(self):
        self.assertIsNone(ha.cohen_kappa(self.rows([(1, 1), (1, 1)]), "a", "b"))


class ScoringMatchesExistingAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items, cls.pop = ha.load()
        cls.out = ha.build(cls.items, cls.pop)

    def test_model_audit_coverage_and_cis(self):
        old = json.loads((RES / "locomo_judge_audit.json").read_text())["weighted"]
        clus = json.loads((RES / "locomo_judge_audit_cluster.json").read_text())["strict"]
        cov = self.out["coverage"]["model_audit"]
        self.assertAlmostEqual(cov["point"], old["coverage_annotator"], places=12)
        self.assertEqual(cov["ci95_stratified"], old["coverage_ci95"])
        self.assertEqual(cov["ci95_conversation_cluster"], clus["ci95_conv_cluster"])

    def test_reference_labels_match_strata(self):
        for x in self.items:
            self.assertEqual(x["stratum"], f"{'cited' if x['citation'] else 'uncited'}_"
                                           f"{'judge_yes' if x['judge'] else 'judge_no'}")

    def test_committed_result_is_reproduced(self):
        committed = json.loads((RES / "locomo_human_audit.json").read_text())
        self.assertEqual(committed, json.loads(json.dumps(self.out)))

    def test_no_dataset_text_in_result(self):
        text = (RES / "locomo_human_audit.json").read_text()
        for field in ('"question":', '"gold_answer":', '"notes":', '"answer":', "annotator_initials"):
            self.assertNotIn(field, text)


if __name__ == "__main__":
    unittest.main()
