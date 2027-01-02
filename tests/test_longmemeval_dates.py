"""Tests for the relative-date experiment (design/prespec_longmemeval_dates.md).

Every conversation, question and answer here is made up, and the model is a fake. Any attempt to
open a network connection fails the test, so no real model can be called.
"""
import copy
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "neurips_experiments"))
import longmemeval_dates_run as R  # noqa: E402
import longmemeval_dates_score as S  # noqa: E402

DIGEST = "d" * 64


def turn(role, content):
    return {"role": role, "content": content}


def record(qid, question, answer, day, sessions, qtype="temporal-reasoning"):
    """One made-up LongMemEval record. sessions: list of (session id, 'YYYY/MM/DD', user text)."""
    return {
        "question_id": qid, "question_type": qtype, "question": question, "answer": answer,
        "question_date": f"{day} (Mon) 09:00",
        "answer_session_ids": [s for s, _, _ in sessions],
        "haystack_session_ids": ["noise"] + [s for s, _, _ in sessions],
        "haystack_dates": ["2030/01/01 (Tue) 08:00"] + [f"{d} (Mon) 08:00" for _, d, _ in sessions],
        "haystack_sessions": [[turn("user", "noise text")]] + [
            [turn("user", t), turn("assistant", "ASSISTANT REPLY"), turn("user", f"bye {s}")]
            for s, _, t in sessions],
    }


DATA = [
    record("c1", "How many days between the kiln repair and the glaze order?", "4 days", "2030/03/20",
           [("s1", "2030/03/04", "I fixed the kiln today."), ("s2", "2030/03/08", "I ordered glaze today.")]),
    record("o1", "Which came first, the zither or the lathe?", "the zither", "2030/03/11",
           [("s3", "2030/03/11", "I got a zither last Friday."), ("s4", "2030/03/11", "The lathe came yesterday.")]),
    record("x1", "What did I fix sixteen days ago?", "the kiln", "2030/03/20",
           [("s1b", "2030/03/04", "I fixed the kiln today.")]),
    record("t1", "How many days ago did I plant the fig?", "2 days", "2030/05/03",
           [("s5", "2030/05/01", "I planted the fig today.")]),
    record("c1_abs", "How many days between the kiln repair and the flood?", "unknown", "2030/03/20",
           [("s1", "2030/03/04", "I fixed the kiln today.")]),
    record("z9", "Where is my hat?", "attic", "2030/03/20", [("s1", "2030/03/04", "Hat.")], "single-session-user"),
]


def config(**decisions):
    cfg = copy.deepcopy(R.load_config())
    cfg["decisions"].update(decisions)
    cfg.update(model_digest=DIGEST, excluded_ids=["t1"],
               question_types={"count": ["c1"], "order": ["o1"], "other": ["x1"]})
    cfg["prompt_sha256"] = R.prompt_fingerprints(cfg)
    return cfg


KEY = {
    "c1": {"question": "q", "reference": "4 days", "type": "count", "kind": "count",
           "accepts": [[4, "day"]], "variants": []},
    "o1": {"question": "q", "reference": "the zither", "type": "order", "kind": "pick",
           "correct": ["zither"], "others": ["lathe"], "variants": []},
    "x1": {"question": "q", "reference": "the kiln", "type": "other", "kind": "text",
           "variants": ["the kiln", "kiln"]},
}


class FakeModel:
    """Answers from a fixed table and records every call. Can stop partway, like a crash."""

    def __init__(self, stop_after=None, reply=None):
        self.calls, self.stop_after, self.reply = [], stop_after, reply

    def __call__(self, system, prompt):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise ConnectionError("fake server went away")
        self.calls.append((system, prompt))
        if self.reply:
            out = self.reply(system, prompt)
            if out is not None:
                return out
        return "unknown" if "Question:" in prompt else f"note {hashlib.md5(prompt.encode()).hexdigest()[:6]}"


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.private, self.public = t / "private", t / "public"
        self.private.mkdir()
        self.dataset = t / "data.json"
        self.dataset.write_text(json.dumps(DATA))
        block = mock.patch("urllib.request.urlopen", side_effect=AssertionError("network call in a test"))
        block.start()
        self.addCleanup(block.stop)
        quiet = mock.patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)
        self.cfg = config()
        self.cfg["dataset_sha256"] = R.sha256(self.dataset)
        self.key_path, self.sheet_path = self.private / "answer_key.json", self.private / "reference_sheet.csv"
        self.key_path.write_text(json.dumps(KEY))
        with self.sheet_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(S.SHEET_FIELDS)
            for q in KEY:
                w.writerow([q, "q", "a", "made-up event", "2030-03-04"])

    def run_it(self, model=None, which="full", cfg=None, digest=DIGEST, name=None):
        return R.run(which, cfg or self.cfg, model or FakeModel(), dataset=self.dataset,
                     private=self.private, public=self.public, get_digest=lambda m: digest, name=name)

    def rows(self, file, name="full"):
        return [json.loads(x) for x in (self.private / name / file).read_text().splitlines()]


class CommittedFiles(unittest.TestCase):
    def test_nick_followup_is_the_unedited_copy(self):
        cfg = R.load_config()
        self.assertEqual(R.sha256(ROOT / "neurips_experiments/nick_followup.py"), cfg["nick_followup_sha256"])

    def test_question_lists_match_section_5_of_the_prespec(self):
        text = (ROOT / "design/prespec_longmemeval_dates.md").read_text()
        text = text.split("## 5. Fixed question lists")[1].split("Judgment calls")[0]
        types = R.load_config()["question_types"]
        for title, kind in (("Counting (52)", "count"), ("Order (39)", "order"), ("Other (27)", "other")):
            block = text.split(f"**{title}**")[1].split("**")[0]
            self.assertEqual(re.findall(r"`(\w+)`", block), types[kind])
        self.assertEqual(sum(map(len, types.values())), 118)

    def test_committed_prompt_hashes_are_current(self):
        cfg = R.load_config()
        self.assertEqual(cfg["prompt_sha256"], R.prompt_fingerprints(cfg))

    def test_committed_decisions_are_the_proposed_ones(self):
        d = R.load_config()["decisions"]
        self.assertEqual((d["main_population"], d["plain_writer_sees_session_date"], d["question_time_resolution"],
                          d["date_format"], d["question_type_changes"], d["f0853d11_accepts"]),
                         ("all", False, "reader", "iso", {}, "as_listed"))

    def test_private_files_are_ignored_by_git(self):
        for name in ("answer_key.json", "reference_sheet.csv", "full/notes.jsonl", "full/answers.jsonl",
                     "full/review.csv", "full/sort_key.json"):
            r = subprocess.run(["git", "check-ignore", "-q", str(R.PRIVATE / name)], cwd=ROOT)
            self.assertEqual(r.returncode, 0, name)
        self.assertEqual(R.PUBLIC.relative_to(ROOT).parts[0], "results")


class Prompts(unittest.TestCase):
    """The expected strings are typed out from section 3 of the pre-spec."""
    DAY = date(2030, 3, 8)

    def test_plain_writer_gets_only_the_user_turns(self):
        self.assertEqual(R.writer_messages("plain", self.DAY, "I ordered glaze.", config()),
                         (R.WRITER, "I ordered glaze."))

    def test_dated_writer_gets_the_prespec_sentences_and_date(self):
        system, prompt = R.writer_messages("dated", self.DAY, "I ordered glaze.", config())
        self.assertEqual(system, R.WRITER + " Write the calendar date of each event as YYYY-MM-DD, worked out from "
                         "the session date. Use YYYY-MM or YYYY if that is all you can work out. Do not use relative "
                         "dates such as yesterday or last Friday. If a date cannot be worked out, leave it out.")
        self.assertEqual(prompt, "Session date: 2030-03-08 (Friday)\nI ordered glaze.")

    def test_reader_prompt_without_session_dates(self):
        for version in ("never", "note_written"):
            self.assertEqual(R.reader_prompt(version, [("A.", self.DAY), ("B.", self.DAY)], date(2030, 3, 20), "Why?", config()),
                             "The notes are in random order.\nNotes:\n- A.\n- B.\n"
                             "Question date: 2030-03-20 (Wednesday)\nQuestion: Why?")

    def test_reader_prompt_with_session_dates(self):
        self.assertEqual(R.reader_prompt("question_answered", [("A.", self.DAY)], date(2030, 3, 20), "Why?", config()),
                         "The notes are in random order.\nNotes:\n"
                         "- (Source conversation session: 2030-03-08 (Friday). Relative dates in this note count from "
                         "this day.) A.\nQuestion date: 2030-03-20 (Wednesday)\nQuestion: Why?")

    def test_date_format_can_be_changed(self):
        cfg = config(date_format="day_month_year")
        system, prompt = R.writer_messages("dated", self.DAY, "x", cfg)
        self.assertIn("as D Month YYYY,", system)
        self.assertTrue(prompt.startswith("Session date: 8 March 2030 (Friday)\n"))

    def test_plain_writer_can_be_shown_the_date(self):
        system, prompt = R.writer_messages("plain", self.DAY, "x", config(plain_writer_sees_session_date=True))
        self.assertTrue(system.startswith(R.WRITER + " "))
        self.assertIn("Keep relative dates", system)
        self.assertEqual(prompt, "Session date: 2030-03-08 (Friday)\nx")

    def test_changing_any_prompt_choice_changes_a_fingerprint(self):
        base = R.prompt_fingerprints(config())
        for change in (dict(date_format="day_month_year"), dict(plain_writer_sees_session_date=True),
                       dict(question_time_resolution="separate_step")):
            self.assertNotEqual(base, R.prompt_fingerprints(config(**change)), change)

    def test_unknown_choice_is_refused(self):
        with self.assertRaises(SystemExit):
            R.prompt_fingerprints({"decisions": dict(config()["decisions"], date_format="roman")})


class Questions(Case):
    def test_population_drops_abstention_other_types_and_excluded(self):
        self.assertEqual([c["id"] for c in R.cases(DATA, self.cfg, "full")], ["c1", "o1", "x1"])
        self.assertEqual([c["id"] for c in R.cases(DATA, self.cfg, "trial")], ["t1"])

    def test_only_user_turns_reach_the_writer(self):
        c = R.cases(DATA, self.cfg, "full")[0]
        self.assertEqual(c["sessions"][0]["text"], "I fixed the kiln today.\nbye s1")

    def test_later_within_day(self):
        data = copy.deepcopy(DATA)
        x = next(r for r in data if r["question_id"] == "o1")
        for time, expected in [("09:00",False), ("09:01",True)]:
            x["haystack_dates"][1] = x["question_date"][:-5]+time
            row = next(c for c in R.cases(data,self.cfg,"full") if c["id"]=="o1")
            self.assertEqual(row["later_support"],expected)

    def test_same_day_groups_and_overlap(self):
        cs = {c["id"]: c for c in R.cases(DATA, self.cfg, "full")}
        self.assertEqual({q: c["same_day"] for q, c in cs.items()}, {"c1": False, "o1": True, "x1": False})
        self.assertEqual(cs["c1"]["group"], cs["x1"]["group"])
        self.assertNotEqual(cs["c1"]["group"], cs["o1"]["group"])
        self.assertFalse(any(c["overlaps_excluded"] for c in cs.values()))
        cfg = dict(self.cfg, excluded_ids=["x1"], question_types={"count": ["c1", "t1"], "order": ["o1"], "other": []})
        self.assertTrue({c["id"]: c for c in R.cases(DATA, cfg, "full")}["c1"]["overlaps_excluded"])

    def test_question_lists_must_cover_the_population(self):
        bad = dict(self.cfg, question_types={"count": ["c1"], "order": ["o1"], "other": []})
        with self.assertRaisesRegex(SystemExit, "x1"):
            R.cases(DATA, bad, "full")

    def test_question_type_can_be_changed(self):
        self.cfg["decisions"]["question_type_changes"] = {"x1": "count"}
        self.assertEqual({c["id"]: c["type"] for c in R.cases(DATA, self.cfg, "full")}["x1"], "count")

    def test_note_order_is_the_seeded_shuffle(self):
        import random
        for q in ("c1", "o1", "abc"):
            want = list(range(6))
            random.Random(f"42:{q}").shuffle(want)
            self.assertEqual(R.note_order(q, list(range(6))), want)


class Running(Case):
    def test_full_run_makes_each_note_once_and_three_answers_per_question(self):
        m = FakeModel()
        self.run_it(m)
        self.assertEqual(len(self.rows("notes.jsonl")), 5 * 2)
        self.assertEqual({(r["id"], r["version"]) for r in self.rows("answers.jsonl")},
                         {(q, v) for q in KEY for v in R.VERSIONS})
        self.assertEqual(len(m.calls), 10 + 9)

    def test_writer_never_sees_a_question_or_reference(self):
        m = FakeModel()
        self.run_it(m)
        writer = [p for s, p in m.calls if s != R.READER]
        self.assertEqual(len(writer), 10)
        for p in writer:
            self.assertFalse(any(x["question"] in p for x in DATA))
            self.assertNotIn("ASSISTANT REPLY", p)

    def test_never_and_question_answered_share_notes_and_order(self):
        m = FakeModel()
        self.run_it(m)
        got = {}
        for s, p in m.calls:
            if s == R.READER and "glaze order" in p:
                v = "question_answered" if "Source conversation" in p else None
                notes = re.findall(r"note \w{6}", p)
                got.setdefault(v, []).append(notes)
        self.assertEqual(len(got[None]), 2)
        self.assertIn(got["question_answered"][0], got[None])
        self.assertNotEqual(*got[None])
        order = {r["version"]: r["session_order"] for r in self.rows("answers.jsonl") if r["id"] == "c1"}
        self.assertEqual(order["never"], order["note_written"])
        self.assertEqual(order["never"], order["question_answered"])

    def test_notes_are_cut_at_35_words_and_the_cut_is_recorded(self):
        long = " ".join(f"w{i}" for i in range(50))
        self.run_it(FakeModel(reply=lambda s, p: None if "Question:" in p else long))
        r = self.rows("notes.jsonl")[0]
        self.assertEqual((len(r["note"].split()), r["raw_words"], r["cut"]), (35, 50, True))

    def test_resume_after_a_stop_repeats_nothing(self):
        for stop in (3, 12):
            with self.subTest(stop=stop):
                name = f"stop{stop}"
                first = FakeModel(stop_after=stop)
                with self.assertRaises(ConnectionError):
                    self.run_it(first, name=name)
                second = FakeModel()
                self.run_it(second, name=name)
                self.assertEqual(len(first.calls) + len(second.calls), 19)
                self.assertFalse(set(first.calls) & set(second.calls))

    def test_stopped_and_unstopped_runs_save_the_same_rows(self):
        self.run_it(name="whole")
        with self.assertRaises(ConnectionError):
            self.run_it(FakeModel(stop_after=7), name="parts")
        self.run_it(name="parts")
        for f in ("notes.jsonl", "answers.jsonl"):
            self.assertEqual(self.rows(f, "whole"), self.rows(f, "parts"))

    def test_finished_run_is_left_untouched(self):
        self.run_it()
        before = {p: p.read_bytes() for p in (self.private / "full").glob("*.jsonl") if p.name != "starts.jsonl"}
        m = FakeModel(reply=lambda s, p: "different")
        self.run_it(m)
        self.assertEqual(m.calls, [])
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_half_written_last_line_is_set_aside_and_redone(self):
        self.run_it()
        path = self.private / "full" / "answers.jsonl"
        text = path.read_text()
        path.write_text(text[:-20])
        m = FakeModel()
        self.run_it(m)
        self.assertEqual(len(m.calls), 1)
        self.assertEqual(path.read_text(), text)
        self.assertTrue((self.private / "full" / "answers.jsonl.partial").exists())

    def test_duplicate_saved_row_is_refused(self):
        self.run_it()
        path = self.private / "full" / "answers.jsonl"
        path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(SystemExit, "twice"):
            self.run_it()

    def test_two_runs_cannot_share_a_folder(self):
        inner = []

        def reply(s, p):
            if not inner:
                inner.append(1)
                with self.assertRaisesRegex(SystemExit, "another run"):
                    self.run_it()
        self.run_it(FakeModel(reply=reply))
        self.assertEqual(inner, [1])

    def test_cut_off_output_is_saved_as_a_failure(self):
        def reply(s, p):
            if s == R.READER and "zither" in p and "Source conversation" in p:
                raise ValueError({"done_reason": "length", "message": {"content": "blah"}})
        m = FakeModel(reply=reply)
        self.run_it(m)
        bad = [r for r in self.rows("answers.jsonl") if r["failure"]]
        self.assertEqual([(r["id"], r["version"], r["failure"], r["answer"]) for r in bad],
                         [("o1", "question_answered", "length", None)])
        again = FakeModel()
        self.run_it(again)
        self.assertEqual(again.calls, [])

    def test_note_that_hits_the_output_limit_keeps_its_first_35_words(self):
        long = " ".join(f"w{i}" for i in range(50))

        def reply(s, p):
            if "Question:" not in p and "ordered glaze" in p:
                raise ValueError({"done_reason": "length", "message": {"content": long}})
        m = FakeModel(reply=reply)
        self.run_it(m)
        limited = {(r["sid"], r["kind"]): r for r in self.rows("notes.jsonl") if r["hit_limit"]}
        self.assertEqual(set(limited), {("s2", "plain"), ("s2", "dated")})
        for r in limited.values():
            self.assertEqual((r["note"], r["raw"], r["failure"], r["cut"]), (" ".join(long.split()[:35]), long, None, True))
        self.assertFalse([r for r in self.rows("answers.jsonl") if r["failure"]])
        shown = [p for s, p in m.calls if s == R.READER and "w34" in p]
        self.assertEqual(len(shown), 3)
        self.assertFalse([p for p in shown if "w35" in p])

    def test_empty_note_at_the_output_limit_still_fails(self):
        def reply(s, p):
            if s == R.WRITER and "ordered glaze" in p:
                raise ValueError({"done_reason": "length", "message": {"content": " \n"}})
        self.run_it(FakeModel(reply=reply))
        note = next(r for r in self.rows("notes.jsonl") if (r["sid"], r["kind"]) == ("s2", "plain"))
        self.assertEqual((note["note"], note["failure"], note["hit_limit"]), (None, "length", True))
        bad = {(r["id"], r["version"]): r["failure"] for r in self.rows("answers.jsonl") if r["failure"]}
        self.assertEqual(bad, {("c1", "never"): "note failed", ("c1", "question_answered"): "note failed"})

    def test_failed_note_fails_only_the_answers_that_need_it(self):
        def reply(s, p):
            if s not in (R.READER, R.WRITER) and "ordered glaze" in p:
                raise ValueError({"done_reason": "stop", "message": {"content": "  "}})
        self.run_it(FakeModel(reply=reply))
        bad = {(r["id"], r["version"]): r["failure"] for r in self.rows("answers.jsonl") if r["failure"]}
        self.assertEqual(bad, {("c1", "note_written"): "note failed"})

    def test_a_broken_reply_stops_the_run_instead_of_counting_as_wrong(self):
        def reply(s, p):
            raise json.JSONDecodeError("bad", "x", 0)
        with self.assertRaises(json.JSONDecodeError):
            self.run_it(FakeModel(reply=reply))
        self.assertEqual(self.rows("notes.jsonl") if (self.private / "full/notes.jsonl").exists() else [], [])

    def test_trial_needs_no_key_and_keeps_its_own_folder(self):
        self.key_path.unlink()
        self.sheet_path.unlink()
        self.run_it(which="trial")
        self.assertEqual({r["id"] for r in self.rows("answers.jsonl", "trial")}, {"t1"})
        self.assertFalse((self.private / "full").exists())

    def test_protocol_has_hashes_and_no_text(self):
        self.run_it()
        text = (self.public / "full" / "protocol.json").read_text()
        p = json.loads(text)
        self.assertEqual(p["answer_key_sha256"], R.sha256(self.key_path))
        self.assertEqual(p["reference_sheet_sha256"], R.sha256(self.sheet_path))
        self.assertEqual(p["model_digest"], DIGEST)
        for word in ("kiln", "zither", "glaze", "lathe"):
            self.assertNotIn(word, text)
        self.assertEqual([x.name for x in (self.public / "full").iterdir()], ["protocol.json"])

    def test_separate_step_adds_one_rewrite_per_plain_note(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["decisions"]["question_time_resolution"] = "separate_step"
        cfg["prompt_sha256"] = R.prompt_fingerprints(cfg)
        m = FakeModel()
        self.run_it(m, cfg=cfg)
        self.assertEqual(len(m.calls), 15 + 9)
        self.assertFalse(any("Source conversation" in p for s, p in m.calls if s == R.READER))


class Refusals(Case):
    def refused(self, pattern, **kw):
        m = FakeModel()
        with self.assertRaisesRegex(SystemExit, pattern):
            self.run_it(m, **kw)
        self.assertEqual(m.calls, [])
        self.assertFalse((self.public / "full").exists())

    def test_wrong_model_digest(self):
        self.refused("model digest", digest="e" * 64)

    def test_model_missing(self):
        self.refused("model digest", digest=None)

    def test_wrong_dataset(self):
        self.dataset.write_text(json.dumps(DATA) + " ")
        self.refused("dataset")

    def test_changed_prompt(self):
        with mock.patch.object(R, "RELATIVE_NOTE", "Changed."):
            self.refused("prompt")

    def test_changed_juli_prompt(self):
        with mock.patch.object(R, "WRITER", "Changed."):
            self.refused("prompt")

    def test_changed_nick_followup(self):
        self.refused("nick_followup", cfg=dict(self.cfg, nick_followup_sha256="0" * 64))

    def test_missing_answer_key(self):
        self.key_path.unlink()
        self.refused("answer key")

    def test_unfinished_answer_key(self):
        self.key_path.write_text(json.dumps(dict(KEY, o1=dict(KEY["o1"], others=[]))))
        self.refused("o1")

    def test_missing_reference_sheet(self):
        self.sheet_path.unlink()
        self.refused("reference sheet")

    def test_unfinished_reference_sheet(self):
        self.sheet_path.write_text(",".join(S.SHEET_FIELDS) + "\nc1,q,a,event,\n")
        self.refused("reference sheet")

    def test_changed_settings_after_the_start(self):
        self.run_it()
        self.key_path.write_text(json.dumps(dict(KEY, x1=dict(KEY["x1"], variants=["kiln"]))))
        with self.assertRaisesRegex(SystemExit, "answer_key_sha256"):
            self.run_it()

    def test_saved_rows_without_a_protocol(self):
        self.run_it()
        (self.public / "full" / "protocol.json").unlink()
        with self.assertRaisesRegex(SystemExit, "protocol"):
            self.run_it()

    def test_digest_comes_from_the_local_model_list(self):
        reply = mock.MagicMock()
        reply.__enter__.return_value.read.return_value = json.dumps(
            {"models": [{"name": "other:1b", "digest": "a"}, {"name": "qwen3.5:9b", "digest": "sha256:" + DIGEST}]}).encode()
        with mock.patch("urllib.request.urlopen", return_value=reply) as u:
            self.assertEqual(R.installed_digest("qwen3.5:9b"), DIGEST)
            self.assertIsNone(R.installed_digest("absent:1b"))
            self.assertTrue(all(c.args[0].endswith("/api/tags") for c in u.call_args_list))


class ScoringAnswers(unittest.TestCase):
    def check_all(self, entry, table):
        for answer, want in table:
            with self.subTest(answer=answer):
                self.assertIs(S.decide(answer, entry), want)

    def test_unrecognized_unit_needs_review(self):
        self.check_all(dict(kind="count", accepts=[[14,"day"]], variants=[]),
                       [("14 seconds",None),("14 business weeks",None),("14",True),("2 weeks",True)])

    def test_counting(self):
        entry = dict(kind="count", accepts=[[21, "day"], [22, "day"]], variants=[])
        self.check_all(entry, [
            ("21 days", True), ("21", True), ("22 days.", True), ("Twenty-one days", True), ("about 21 days", True),
            ("3 weeks", True), ("three weeks", True), ("20 days", False), ("21 weeks", False), ("21 months", False),
            ("Unknown.", False), ("21 days (2030-03-04 to 2030-03-25)", True), ("21 days, from March 4 to 25 March 2030", True),
            ("21 or 30 days", None), ("20-21 days", None), ("more than 21 days", None), ("not 21 days", None),
            ("some time", None), ("Unknown, maybe 21 days", None), ("21 and a half days", None)])

    def test_replies_that_seem_to_give_two_answers_go_to_a_person(self):
        count = dict(kind="count", accepts=[[21, "day"], [22, "day"]], variants=["21 or 22 days"])
        pick = dict(kind="pick", correct=["zither"], others=["lathe"], variants=[])
        order = dict(kind="list", items=[["kiln"], ["glaze"]], variants=[])
        self.check_all(count, [("21 days or 22 days", None), ("21 days, or a couple of weeks", None), ("either 21 days", None),
                               ("21 days. 30 days.", None), ("21 or 22 days", True)])
        self.check_all(pick, [("The zither or the lathe", None), ("The zither or the drum", None), ("zither, lathe", None)])
        self.check_all(order, [("kiln, glaze or glaze, kiln", None), ("kiln, glaze, or maybe the reverse", None)])
        self.check_all(dict(kind="text", variants=["kiln"]), [("kiln or lathe", None)])

    def test_counting_weeks_months_and_words(self):
        self.check_all(dict(kind="count", accepts=[[1, "week"]], variants=[]),
                       [("a week", True), ("7 days", True), ("one week", True), ("8 days", False), ("1 month", False)])
        self.check_all(dict(kind="count", accepts=[[2, "month"]], variants=[]),
                       [("2 months", True), ("60 days", False), ("8 weeks", False)])
        self.check_all(dict(kind="count", accepts=[[5.5, "week"]], variants=[]), [("5.5 weeks", True), ("5 weeks", False)])
        self.check_all(dict(kind="count", accepts=[[45, "month"]], variants=["3 years and 9 months"]),
                       [("3 years and 9 months.", True), ("3 years and 8 months", None)])

    def test_pick_one(self):
        self.check_all(dict(kind="pick", correct=["zither"], others=["lathe", "electric zither"], variants=[]), [
            ("The zither", True), ("lathe", False), ("The electric zither.", False), ("unknown", False),
            ("The zither came before the lathe", None), ("The instrument", None), ("not the zither", None)])

    def test_wrong_option_in_a_longer_reply_goes_to_a_person(self):
        entry = dict(kind="pick", correct=["evening pottery class"], others=["lathe demonstration"], variants=[])
        self.check_all(entry, [
            ("The pottery class, before the lathe demonstration", None), ("You ran the pottery class first; the lathe demonstration came later", None),
            ("The lathe demonstration came first", None), ("The lathe demonstration.", False), ("lathe demonstration", False),
            ("The evening pottery class", True), ("The evening pottery class came first", True)])

    def test_replies_that_may_say_unknown_go_to_a_person(self):
        pick = dict(kind="pick", correct=["zither"], others=["lathe"], variants=[])
        self.check_all(pick, [
            ("Unknown. The notes only mention the zither.", None), ("Unknown, only the zither is mentioned", None),
            ("The notes cannot confirm when the zither was bought", None), ("I can’t tell, but the zither is mentioned", None),
            ("There is no date for the zither", None), ("unknown", False), ("The zither", True), ("The zither came first", True)])
        order = dict(kind="list", items=[["kiln"], ["glaze"], ["fig"]], variants=[])
        self.check_all(order, [
            ("Unknown for kiln, glaze and fig", None), ("Unknown. The notes mention kiln, glaze and fig without dates.", None),
            ("Unclear: glaze, kiln, fig", None), ("unknown", False), ("kiln, glaze, fig", True), ("glaze, kiln, fig", False)])

    def test_ambiguous_replies(self):
        self.check_all(dict(kind="pick", correct=["zither"], others=["lathe"], variants=[]), [
            ("Hard to tell. Zither", None), ("Zither? I lack dates.", None),
            ("Zither was mentioned, but the order is ambiguous.", None), ("Zither", True)])
        self.check_all(dict(kind="count", accepts=[[5,"week"]], variants=["5 weeks"]), [
            ("5 1/4 weeks", None), ("5 3/4 weeks", None), ("5½ weeks", None),
            ("-5 weeks", None), ("−5 weeks", None), ("5 weeks", True),
            ("5 1/2 weeks", False), ("5 weeks from 1/2/2030", True)])

    def test_uncertain_and_negative_counts(self):
        self.check_all(dict(kind="count", accepts=[[5, "week"]], variants=["5 weeks"]), [
            ("hard to tell, 5 weeks", None), ("Hard  to tell, five weeks", None),
            ("minus 5 w eeks", None), ("minus 5 weeks", None), ("Minus five weeks", None),
            ("negative five weeks", None), ("−five weeks", None), ("Maybe 35 days", None),
            ("5 weeks", True), ("five weeks", True), ("35 days", True),
            ("About 5 weeks", True), ("4 weeks", False), ("unknown", False)])

    def test_one_half_is_not_a_date(self):
        self.check_all(dict(kind="count", accepts=[[5.5, "week"]], variants=[]), [
            ("5 1/2 weeks", True), ("About 5 1/2 weeks", True), ("5-1/2 weeks", True), ("4 1/2 weeks", False), ("5 weeks", False),
            ("five and a half weeks", None)])
        self.check_all(dict(kind="count", accepts=[[21, "day"]], variants=[]), [("21 days (3/4 to 3/25)", True), ("21 days, from 1/2/2030", True)])

    def test_full_list(self):
        self.check_all(dict(kind="list", items=[["kiln", "oven"], ["glaze"], ["fig"]], variants=[]), [
            ("Kiln, glaze, fig", True), ("1. oven 2. glaze 3. fig", True), ("glaze, kiln, fig", False),
            ("kiln, glaze", None), ("fig after glaze after kiln", None), ("unknown", False),
            ("kiln, glaze, fig, kiln", None)])

    def test_other(self):
        self.check_all(dict(kind="text", variants=["the kiln", "kiln"]), [
            ("The kiln.", True), ("kiln", True), ("It was the kiln", None), ("the lathe", None), ("Unknown", False)])


class DraftingTheKey(unittest.TestCase):
    def draft(self, question, answer, kind="count", qid="q", **decisions):
        case = dict(id=qid, type=kind, question=question, reference=answer)
        return S.draft_entry(case, config(**decisions)["decisions"])

    def test_plain_counts_are_filled_in(self):
        for q, a, want in (("How many weeks ago?", 4, [[4, "week"]]), ("How many days?", "9 days.", [[9, "day"]]),
                           ("How many days?", "9 days. 10 days (including the last day) is also acceptable.", [[9, "day"], [10, "day"]]),
                           ("How long?", "Two weeks", [[2, "week"]]), ("How many months ago?", "Five months ago", [[5, "month"]]),
                           ("How long?", "5.5 weeks", [[5.5, "week"]])):
            self.assertEqual(self.draft(q, a)["accepts"], want, a)

    def test_anything_less_plain_is_left_for_a_person(self):
        for a in ("2 weeks for A, 3 weeks for B, so 5 weeks", "3 years and 9 months", "One week. 7 to 10 days is fine."):
            e = self.draft("How long?", a)
            self.assertEqual(e["accepts"], [])
            self.assertTrue(S.entry_problem(e))

    def test_order_questions_are_left_for_a_person(self):
        e = self.draft("Which came first, the zither or the lathe?", "zither", "order")
        self.assertEqual((e["kind"], e["others"]), ("pick", []))
        self.assertTrue(S.entry_problem(e))
        self.assertEqual(self.draft("What is the order of the three trips?", "A, B, C", "order")["kind"], "list")

    def test_choice_for_the_question_with_a_faulty_reference(self):
        ref = "9 days. 3 days (including the last day) is also acceptable."
        self.assertEqual(self.draft("How many days?", ref, qid="f0853d11")["accepts"], [[9, "day"], [3, "day"]])
        fixed = self.draft("How many days?", ref, qid="f0853d11", f0853d11_accepts="first_count_and_inclusive")
        self.assertEqual(fixed["accepts"], [[9, "day"], [10, "day"]])


class Statistics(unittest.TestCase):
    def test_comparison_counts_and_points(self):
        a, b = {"p": 1, "q": 1, "r": 0, "s": 1}, {"p": 0, "q": 1, "r": 1, "s": 0}
        r = S.compare(a, b, list("pqrs"), dict(p=1, q=2, r=3, s=4))
        self.assertEqual((r["n"], r["only_first"], r["only_second"], r["net"], r["points"]), (4, 2, 1, 1, 25.0))
        lo, hi = r["interval"]
        self.assertTrue(lo <= 25 <= hi)
        self.assertEqual(r, S.compare(a, b, list("pqrs"), dict(p=1, q=2, r=3, s=4)))

    def test_interval_resamples_groups_not_questions(self):
        ids = [f"q{i}" for i in range(40)]
        a = {q: int(i < 20) for i, q in enumerate(ids)}
        b = dict.fromkeys(ids, 0)
        alone = S.compare(a, b, ids, {q: q for q in ids})["interval"]
        tied = S.compare(a, b, ids, {q: i // 10 for i, q in enumerate(ids)})["interval"]
        self.assertGreater(tied[1] - tied[0], 2 * (alone[1] - alone[0]))

    def test_empty_subset(self):
        self.assertIsNone(S.compare({}, {}, [], {}))

    def scored(self, gains):
        """gains: per question (never, question_answered, note_written)."""
        ids = [f"q{i}" for i in range(len(gains))]
        return ids, {v: {q: g[i] for q, g in zip(ids, gains)} for i, v in enumerate(("never", "question_answered", "note_written"))}

    def test_prediction_1_needs_more_than_5_points(self):
        for extra, want in ((5, False), (6, True)):
            ids, right = self.scored([(0, 0, 1)] * extra + [(0, 0, 0)] * (118 - extra))
            self.assertIs(S.predictions(right, ids, {q: "count" for q in ids}, {q: q for q in ids})["1"]["held"], want)

    def test_prediction_2_range_is_12_to_35(self):
        for extra, want in ((11, False), (12, True), (35, True), (36, False)):
            ids, right = self.scored([(0, 0, 1)] * extra + [(0, 0, 0)] * (118 - extra))
            self.assertIs(S.predictions(right, ids, {q: "count" for q in ids}, {q: q for q in ids})["2"]["held"], want)

    def test_prediction_4_compares_points_not_question_counts(self):
        # Counting: 4 of 40 gained (10 points). Order: 3 of 10 gained (30 points).
        ids, right = self.scored([(0, 0, 1)] * 4 + [(0, 0, 0)] * 36 + [(0, 0, 1)] * 3 + [(0, 0, 0)] * 7)
        types = {q: "count" if i < 40 else "order" for i, q in enumerate(ids)}
        p = S.predictions(right, ids, types, {q: q for q in ids})["4"]
        self.assertAlmostEqual(p["points"], -20)
        self.assertIs(p["held"], False)

    def test_prediction_3_needs_a_clear_lead(self):
        for counts, want in ((dict(missing=3, wrong_date=2, good_note=1), True), (dict(missing=2, wrong_date=2, good_note=0), False),
                             (dict(missing=0, wrong_date=0, good_note=0), False)):
            self.assertIs(S.prediction_3(counts), want)


class ScoringARun(Case):
    ANSWERS = {("c1", "never"): "unknown", ("c1", "question_answered"): "5 days", ("c1", "note_written"): "4 days",
               ("o1", "never"): "The zither, then the lathe", ("o1", "question_answered"): "The zither, then the lathe",
               ("o1", "note_written"): "lathe",
               ("x1", "never"): "unknown", ("x1", "question_answered"): "kiln", ("x1", "note_written"): "kiln"}

    def setUp(self):
        super().setUp()
        self.run_it()
        path = self.private / "full" / "answers.jsonl"
        rows = [dict(r, answer=self.ANSWERS[r["id"], r["version"]]) for r in self.rows("answers.jsonl")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.at = dict(private=self.private, public=self.public, name="full")

    def fill(self, path, **values):
        rows = S.read_csv(path)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, **{k: v(r) if callable(v) else v for k, v in values.items()}))

    def score(self):
        S.review(**self.at)
        self.fill(self.private / "full" / "review.csv", right_yes_no="yes")
        return S.score(**self.at)

    def test_review_shows_each_undecided_answer_once_without_the_version(self):
        S.review(**self.at)
        path = self.private / "full" / "review.csv"
        rows = S.read_csv(path)
        self.assertEqual([r["answer"] for r in rows], ["The zither, then the lathe"])
        for v in R.VERSIONS:
            self.assertNotIn(v, path.read_text())

    def test_scoring_waits_for_the_review(self):
        with self.assertRaisesRegex(SystemExit, "review"):
            S.score(**self.at)
        S.review(**self.at)
        with self.assertRaisesRegex(SystemExit, "review"):
            S.score(**self.at)
        self.assertFalse((self.public / "full" / "scores.json").exists())

    def test_scores(self):
        r = self.score()
        self.assertEqual(r["right"], {"never": 1, "note_written": 2, "question_answered": 2})
        self.assertEqual(r["decided_by_hand"], {"never": 1, "note_written": 0, "question_answered": 1})
        self.assertEqual(r["comparisons"]["all"]["note_written minus never"]["net"], 1)
        self.assertEqual(r["comparisons"]["same_day"]["note_written minus never"]["net"], -1)
        self.assertEqual(r["comparisons"]["earlier_session"]["note_written minus never"]["net"], 2)
        self.assertEqual(r["main_population"], "all")
        self.assertIn("without_overlap", r["comparisons"])
        for name in ("no_later_support", "without_f0853d11"):
            self.assertEqual(r["comparisons"][name], r["comparisons"]["all"])
        self.assertEqual(set(r["notes"]), {"plain", "dated"})

    def test_notes_that_hit_the_limit_are_reported_for_each_kind(self):
        path = self.private / "full" / "notes.jsonl"
        rows = [dict(r, hit_limit=r["kind"] == "dated" and r["sid"] in ("s1", "s2")) for r in self.rows("notes.jsonl")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        notes = self.score()["notes"]
        self.assertEqual((notes["plain"]["hit_limit"], notes["dated"]["hit_limit"]), (0, 2))

    def test_published_scores_have_no_text(self):
        self.score()
        for p in (self.public / "full").iterdir():
            for word in ("kiln", "zither", "lathe", "glaze"):
                self.assertNotIn(word, p.read_text(), p.name)

    def test_results_are_never_overwritten(self):
        self.score()
        before = (self.public / "full" / "scores.json").read_bytes()
        for step in (S.score, S.review):
            with self.assertRaisesRegex(SystemExit, "exists"):
                step(**self.at)
        self.assertEqual(before, (self.public / "full" / "scores.json").read_bytes())

    def test_incomplete_run_is_refused(self):
        path = self.private / "full" / "answers.jsonl"
        path.write_text("".join(x + "\n" for x in path.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(SystemExit, "not finished"):
            S.review(**self.at)

    def test_changed_key_is_refused(self):
        self.key_path.write_text(json.dumps(dict(KEY, x1=dict(KEY["x1"], variants=["x"]))))
        with self.assertRaisesRegex(SystemExit, "answer key"):
            S.review(**self.at)

    def test_failures_count_as_wrong_and_are_not_sorted(self):
        path = self.private / "full" / "answers.jsonl"
        rows = [dict(r, answer=None, failure="length") if (r["id"], r["version"]) == ("x1", "note_written") else r
                for r in self.rows("answers.jsonl")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        r = self.score()
        self.assertEqual((r["right"]["note_written"], r["failures"]["note_written"]), (1, 1))
        self.assertEqual(r["percent_right"]["all"]["note_written"], 33.33)
        S.sort_sheets(**self.at)
        key = json.loads((self.private / "full" / "sort_key.json").read_text())
        self.assertNotIn(["x1", "note_written"], list(key.values()))
        for name in ("sorter_1", "sorter_2"):
            self.fill(self.private / "full" / f"errors_{name}.csv", group="2")
        S.agreement(**self.at)
        e = S.errors(**self.at)
        self.assertEqual(e["failed_calls"], {"note_written": ["x1"], "question_answered": []})
        self.assertEqual(sum(e["groups"]["note_written"].values()), 1)

    def sheets(self):
        self.score()
        S.sort_sheets(**self.at)
        return [self.private / "full" / f"errors_{s}.csv" for s in ("sorter_1", "sorter_2")]

    def test_error_sheets_hide_the_version_and_the_answer(self):
        one, two = self.sheets()
        self.assertEqual(one.read_text(), two.read_text())
        rows = S.read_csv(one)
        key = json.loads((self.private / "full" / "sort_key.json").read_text())
        self.assertEqual(sorted(key.values()), [["c1", "question_answered"], ["o1", "note_written"]])
        self.assertEqual({r["item"] for r in rows}, set(key))
        text = one.read_text()
        for hidden in (*R.VERSIONS, "5 days"):
            self.assertNotIn(hidden, text)
        self.assertIn("made-up event: 2030-03-04", text)
        self.assertIn("Source conversation session: 2030-03-0", text)

    def test_agreement_then_settled_groups(self):
        one, two = self.sheets()
        key = json.loads((self.private / "full" / "sort_key.json").read_text())
        dated = next(i for i, v in key.items() if v[1] == "note_written")
        self.fill(one, group=lambda r: "1a" if r["item"] == dated else "2")
        self.fill(two, group=lambda r: "1b" if r["item"] == dated else "3")
        a = S.agreement(**self.at)
        self.assertEqual((a["items"], a["same_group"]), (2, 1))
        settled = self.private / "full" / "errors_settled.csv"
        with self.assertRaisesRegex(SystemExit, "errors_settled"):
            S.errors(**self.at)
        self.fill(settled, group=lambda r: "1b" if r["item"] == dated else "2")
        e = S.errors(**self.at)
        self.assertEqual(e["groups"]["note_written"], {"missing": 1, "wrong_date": 0, "good_note": 0, "benchmark": 0})
        self.assertEqual(e["missing_split"]["note_written"], {"event_missing": 0, "date_missing": 1})
        self.assertIs(e["prediction_3_held"], True)

    def test_bad_group_label_is_refused(self):
        one, two = self.sheets()
        self.fill(one, group="7")
        self.fill(two, group="2")
        with self.assertRaisesRegex(SystemExit, "group"):
            S.agreement(**self.at)


if __name__ == "__main__":
    unittest.main()
