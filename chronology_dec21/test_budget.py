import json
import unittest

import numpy as np

from budget import CAPS, HERE, changes, evaluate


class BudgetTests(unittest.TestCase):
    def test_displacement_and_ties(self):
        text = ['new item'] * 10
        # Turn 5 ranks fifth at K=5, then sixth when one older turn outranks it.
        a = evaluate(text, {5}, np.array([1] + [0] * 9), 'item')
        self.assertEqual(a[:2, 3].tolist(), [1, 0])
        self.assertEqual(a[:2, 5].tolist(), [1, 1])
        self.assertEqual(changes(a[:1, 3], a[1:2, 3]), dict(gained=0, lost=1))

    def test_labels_outside_cutoff_and_display(self):
        text = ['turn'] * 6
        a = evaluate(text, {1, 6}, np.zeros(6), 'test')
        self.assertFalse(a[:, :-1].any())
        a = evaluate(text, set(range(6)), np.zeros(6), 'test')
        self.assertEqual(a[-1].tolist(), [1, 0, 0, 0, 0, 1, 1, 6])

    def test_published_counts_and_pairing(self):
        data = json.loads((HERE / 'budget.json').read_text())
        rows = data['budgets']
        self.assertEqual(list(rows), [str(c or 'full') for c in CAPS])
        old = json.loads((HERE / 'results.json').read_text())['truncated']['hits']
        for cap, store in [('50', 'fifo'), ('full', 'full')]:
            for method in ('recent', 'dense', 'bm25'):
                self.assertEqual(rows[cap][method], old[store + '_' + method])
        previous = None
        for row in rows.values():
            self.assertEqual(row['recent'], 1)
            for method in ('dense', 'bm25'):
                self.assertLessEqual(row[method], row['fits5'])
                transition = row[method + '_to_full']
                self.assertEqual(rows['full'][method] - row[method],
                                 transition['gained'] - transition['lost'])
                if previous:
                    delta = row[method + '_from_previous']
                    self.assertEqual(row[method] - previous[method], delta['gained'] - delta['lost'])
                    self.assertGreaterEqual(row['held'], previous['held'])
            previous = row
        self.assertEqual(len(data['disjoint_orders']), 100)

    def test_storage_display_comparison(self):
        data = json.loads((HERE / 'budget.json').read_text())
        rows = data['budgets']
        index = CAPS.index(400)
        for method, wide, expected in [('dense', 'dense10', (-9.7, 12.5)),
                                       ('bm25', 'bm25_10', (-19.4, 11.7))]:
            paired = data['full5_to_400x10'][method]
            self.assertEqual(rows['400'][wide] - rows['full'][method],
                             paired['gained'] - paired['lost'])
            differences = [100 * (r[wide][index] - r[method][-1]) / r['n']
                           for r in data['disjoint_orders']]
            self.assertEqual((round(min(differences), 1), round(max(differences), 1)), expected)
            self.assertEqual(rows['400'][method + '_to_full']['gained']
                             - rows['400'][method + '_to_full']['lost'],
                             rows['full'][method] - rows['400'][method])
