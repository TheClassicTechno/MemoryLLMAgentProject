"""Recompute paired reader estimates from anonymous conversation totals."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import random
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def extract(folder):
    # The original audit validates coverage, alignment and judge provenance.
    sys.argv = ['reader.py', str(folder)]
    with contextlib.redirect_stdout(io.StringIO()):
        audit = runpy.run_path(str(HERE / 'reader.py'))
    arms = audit['arms']
    result = {}
    for name, (a, b) in audit['s'].CONTRASTS.items():
        groups = []
        for cid in sorted({k[0] for k in arms[a]}):
            pairs = [(r['judge'], arms[b][k]['judge']) for k, r in arms[a].items() if k[0] == cid]
            complete = [(x, y) for x, y in pairs if None not in (x, y)]
            groups.append(dict(total=len(pairs), n=len(complete),
                               left=sum(x for x, _ in complete), right=sum(y for _, y in complete),
                               low=sum((x or 0) - (1 if y is None else y) for x, y in pairs),
                               high=sum((1 if x is None else x) - (y or 0) for x, y in pairs)))
        result[name] = groups
    return result


def verify(counts):
    saved = json.loads((HERE / 'reader.json').read_text())['contrasts']
    assert saved.keys() == counts.keys()
    for name, groups in counts.items():
        expected = saved[name]['judge']
        def diff(sample):
            n = sum(g['n'] for g in sample)
            return sum(g['left'] for g in sample) / n - sum(g['right'] for g in sample) / n
        assert len(groups) == 10 and sum(g['total'] for g in groups) == 1122
        assert sum(g['n'] for g in groups) == expected['n']
        assert diff(groups) == expected['diff']
        assert [sum(g[k] for g in groups) / 1122 for k in ('low', 'high')] == expected['all_row_bounds']
        rng = random.Random(2)
        samples = [diff([rng.choice(groups) for _ in groups]) for _ in range(2000)]
        np.testing.assert_allclose(np.percentile(samples, [2.5, 97.5]), expected['ci95'], rtol=0, atol=1e-12)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract', type=Path, help='Local study checkout with restricted records')
    args = parser.parse_args()
    if args.extract:
        counts = extract(args.extract)
        verify(counts)
        print(json.dumps(counts, indent=2))
    else:
        verify(json.loads((HERE / 'paired_counts.json').read_text()))
        print('Reader estimates, paired bootstrap intervals and missing-verdict bounds match.')
