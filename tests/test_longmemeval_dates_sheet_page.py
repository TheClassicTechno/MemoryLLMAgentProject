"""Tests for the event and date page. Uses made-up questions only."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neurips_experiments"))
import longmemeval_dates_sheet_page as P

QUESTIONS = [dict(id=q, type="count", question=f"Made-up question {q}?", reference="3 days", asked="2030/03/20 (Wed) 09:00",
                  sessions=[dict(sid="s1", stamp="2030/03/04 (Mon) 09:00", day="2030-03-04", later=False,
                                 turns=[dict(role="user", text="Made up.", marked=True), dict(role="assistant", text="Yes.", marked=False)])])
             for q in ("a", "b")]
ROW = dict(event="kiln repaired", date="2030-03-04", source="s1:1", how="said today")


class SheetPage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.private, self.public = Path(tmp.name) / "private", Path(tmp.name) / "public"
        self.private.mkdir()
        self.sheet = P.Sheet(QUESTIONS, self.private, self.public)

    def test_dates(self):
        for text in ("2030-03-04", "2030-03", "2030", "about 2030-03", "2030-03-01 to 2030-03-04", "none"):
            self.assertIsNone(P.date_problem(text), text)
        for text in ("2030-02-30", "2030-13", "March 4", "4/3/2030", "yesterday", ""):
            self.assertIsNotNone(P.date_problem(text), text)

    def test_starts_empty_and_saves_what_is_typed(self):
        self.assertTrue(all(q["rows"] == [] and not q["checked"] for q in self.sheet.everything()["questions"]))
        self.sheet.save("a", [dict(event="kiln", date="")])
        again = P.Sheet(QUESTIONS, self.private, self.public).everything()["questions"][0]
        self.assertEqual((again["rows"], again["checked"]), ([dict(event="kiln", date="", source="", how="")], False))

    def test_only_finished_questions_can_be_checked(self):
        for rows in ([], [dict(event="kiln", date="")], [dict(event="", date="2030-03-04")], [dict(event="kiln", date="soon")],
                     [dict(ROW, source="")], [dict(ROW, how=" ")]):
            with self.assertRaisesRegex(ValueError, "not finished"):
                self.sheet.save("a", rows, checked=True)
        self.assertTrue(self.sheet.save("a", [ROW], checked=True)["checked"])
        self.assertTrue(self.sheet.save("a", [ROW], note="later")["checked"])
        self.assertFalse(self.sheet.save("a", [dict(ROW, date="2030-03-05")])["checked"])

    def test_export_matches_what_the_run_expects(self):
        self.sheet.save("a", [ROW, dict(ROW, event="glaze bought", date="none")], checked=True)
        with self.assertRaisesRegex(ValueError, "1 questions"):
            self.sheet.export()
        self.assertFalse(self.sheet.csv_path.exists())
        self.sheet.save("b", [ROW], checked=True)
        self.assertEqual(self.sheet.export()["rows"], 3)
        with self.sheet.csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), P.SHEET_FIELDS)
        self.assertEqual([r["question_id"] for r in rows], ["a", "a", "b"])
        self.assertEqual(P.R.sheet_problems(self.sheet.csv_path, {"a": "count", "b": "count"}), [])

    def test_the_log_names_the_message_behind_each_date(self):
        with self.assertRaisesRegex(ValueError, "unknown message"):
            self.sheet.save("a", [dict(ROW, source="s1:9")])
        self.sheet.save("a", [ROW], note="clear", checked=True)
        self.sheet.save("b", [dict(ROW, source="s1:2")], checked=True)
        self.sheet.export()
        with self.sheet.log_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), P.LOG_FIELDS)
        self.assertEqual([(r["question_id"], r["session_id"], r["message"], r["role"], r["how"], r["note"]) for r in rows],
                         [("a", "s1", "1", "user", "said today", "clear"), ("b", "s1", "2", "assistant", "said today", "")])

    def test_read_only_once_a_full_run_has_started(self):
        (self.public / "full").mkdir(parents=True)
        (self.public / "full/protocol.json").write_text(json.dumps({"set": "full"}))
        with self.assertRaisesRegex(ValueError, "full run"):
            self.sheet.save("a", [ROW])
        with self.assertRaisesRegex(ValueError, "full run"):
            self.sheet.export()


if __name__ == "__main__":
    unittest.main()
