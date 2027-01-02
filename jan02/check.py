"""Verify aggregate contrasts without private responses. Run with Python and NumPy."""
from pathlib import Path
import random
import json
import numpy as np

base = Path(__file__).resolve().parent
report = json.loads((base / 'results.json').read_text())
totals = json.loads((base.parent / 'review_dec27/reader_totals.json').read_text())
data = {(arm, field, cid): (n, value) for arm, field, cid, n, value in totals}
ids = list(range(10))
n = np.array([data['dense', 'hit', i][0] for i in ids])
assert n.sum() == 1122
rng = random.Random(2)
draws = [[rng.randrange(10) for _ in ids] for _ in range(2000)]


def verify(sums, result):
    means = [100*sum(sums[i] for i in draw)/sum(n[i] for i in draw) for draw in draws]
    loo = [100*sum(np.delete(sums, i))/sum(np.delete(n, i)) for i in ids]
    expected = dict(points=100*sum(sums)/sum(n), equal_conversation=100*np.mean(sums/n),
                    ci95=np.percentile(means, [2.5, 97.5]), omit_one_range=[min(loo), max(loo)])
    for key, target in expected.items():
        np.testing.assert_allclose(result[key], target, rtol=0, atol=1e-9)


def values(arm, metric):
    return np.array([data[arm, metric, i][1] for i in ids])


for metric in ('f1', 'exact'):
    for arm in ('recency', 'bm25', 'fusion'):
        verify(values('dense', metric)-values(arm, metric), report[metric]['dense_minus'][arm])
    cells = report[metric]['partition']
    counts = {key: np.array(row['counts']) for key, row in cells.items()}
    np.testing.assert_array_equal(sum(counts.values()), n)
    assert cells['absent']['n'] == 1021
    for arm in ('dense', 'recency'):
        np.testing.assert_array_equal(counts[arm+'_only'] + counts['both'], values(arm, 'hit'))
    net = np.zeros(10)
    for key, row in cells.items():
        assert sum(counts[key]) == row['n']
        sums = np.array(row['sums'])
        assert np.all(abs(sums) <= counts[key]+1e-9)
        if row['n']:
            np.testing.assert_allclose(100*sum(sums)/row['n'], row['within'], atol=1e-9)
        verify(sums, row['contribution'])
        net += sums
    np.testing.assert_allclose(net, values('dense', metric)-values('recency', metric), atol=1e-9)
print('All six contrasts and ten cell contributions reconcile with the saved conversation totals.')
