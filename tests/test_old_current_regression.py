"""Exercise this gate on a fresh run via MEMORY_UPDATE_RECORDS=/path/to/records.jsonl."""
import json
import os
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/nick_followup/benchmark_updates.jsonl'
# Historical passes are pinned per condition and probe. New passes are welcome.
CASES = {
    '07741c44': (({'under my bed'}, {'in a shoe rack in my closet', 'in the shoe rack in my closet'}),
                 {'raw': (True, False), 'compressed': (False, False)}),
    '031748ae': (({'4', 'four'}, {'5', 'five'}),
                 {'raw': (True, True), 'compressed': (False, True)}),
    'f685340e': (({'weekly', 'every week'}, {'every other week', 'every two weeks'}),
                 {'raw': (False, True), 'compressed': (True, False)}),
    'c6853660': (({'one cup', '1 cup'}, {'two cups', '2 cups'}),
                 {'raw': (True, True), 'compressed': (False, True)}),
}


class TestOldCurrent(unittest.TestCase):
    def test_preserve_passing_probes(self):
        records = [json.loads(line) for line in Path(os.environ.get('MEMORY_UPDATE_RECORDS', DEFAULT)).read_text().splitlines()]
        self.assertCountEqual([r['id'] for r in records], CASES.keys())
        for row in records:
            aliases, baseline = CASES[row['id']]
            self.assertEqual(len(row['snapshots']), 2)
            for note in row['snapshots']:
                self.assertTrue(0 < len(note.split()) <= 35)
            for condition, required in baseline.items():
                answers = row['answers'][condition]
                self.assertEqual(len(answers), 2)
                for index, answer in enumerate(answers):
                    with self.subTest(case=row['id'], condition=condition, probe=('previous', 'current')[index]):
                        self.assertTrue(answer.strip())
                        if required[index]:
                            normalized = ' '.join(re.findall(r'[a-z0-9]+', answer.lower()))
                            self.assertIn(normalized, aliases[index])


if __name__ == '__main__':
    unittest.main()
