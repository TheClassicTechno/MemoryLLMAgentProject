"""Tests for the per-session-notes memory update (Study E), with the language model replaced."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neurips_experiments"))

import locomo_notes_study as m  # noqa: E402


def fake_chat(mode):
    """mode 'echo': merge returns both notes concatenated (no compression; worst case).
    mode 'long': every note is 3x the cap. mode 'good': outputs respect the requested length."""
    def chat(system, user, num_predict):
        if user.startswith("Note 1:"):
            a = user.split("Note 1:\n", 1)[1].split("\n\nNote 2:\n", 1)[0]
            b = user.split("\n\nNote 2:\n", 1)[1].split("\n\nThese two memory notes", 1)[0]
            n = int(user.split("one note of at most ", 1)[1].split(" words", 1)[0])
            out = a + " " + b if mode == "echo" else " ".join((a + " " + b).split()[:n])
            return out, "stop"
        session_words = user.split("\n\nWrite a memory note", 1)[0].split()
        n = m.NOTE_CAP * 3 if mode == "long" else m.NOTE_ASK
        return " ".join((session_words * 10)[:n]), "stop"
    return chat


class NotesMemoryTest(unittest.TestCase):
    def run_stream(self, mode, budget=300, n_sessions=25):
        notes, logs = [], []
        with mock.patch.object(m, "chat", fake_chat(mode)):
            for i in range(n_sessions):
                notes, log = m.update(notes, "sys", f"day {i}", f"A: session {i} " + "word " * 300, budget)
                logs += log
                self.assertLessEqual(sum(map(m.nw, notes)), budget)
                self.assertTrue(all(m.nw(n) <= m.NOTE_CAP for n in notes[-1:]))
        return notes, logs

    def test_budget_holds_when_model_complies(self):
        notes, logs = self.run_stream("good")
        self.assertEqual(sum(e["cut"] for e in logs), 0)
        self.assertIn("day 24", notes[-1])  # newest session is always kept

    def test_budget_holds_when_merge_echoes(self):
        notes, logs = self.run_stream("echo")
        merges = [e for e in logs if e["op"] == "merge"]
        self.assertTrue(merges and all(e["cut"] for e in merges))
        self.assertIn("day 24", notes[-1])

    def test_overlong_notes_are_cut_and_counted(self):
        _, logs = self.run_stream("long")
        notes = [e for e in logs if e["op"] == "note"]
        self.assertTrue(all(e["cut"] and e["words"] == 3 * m.NOTE_CAP for e in notes))

    def test_merge_limit_is_half_of_inputs(self):
        _, logs = self.run_stream("good")
        for e in logs:
            if e["op"] == "merge":
                self.assertEqual(e["limit"], e["in_words"] // 2)


if __name__ == "__main__":
    unittest.main()
