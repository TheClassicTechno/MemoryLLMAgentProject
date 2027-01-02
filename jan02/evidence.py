"""Read frozen replay inputs from the supplied data directory. Emit aggregates only."""
from pathlib import Path
import json
import random
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
REPLAY = BASE.parent / 'review_dec27'
sys.path.insert(0, str(REPLAY))
from paired import l, model, digest, arms

CELLS = ('absent', 'neither', 'dense_only', 'recency_only', 'both')


def collect(data):
    l.DATA = data / 'locomo/locomo10.json'
    folder = data / 'paired27'
    cfg = json.loads((folder / 'settings.json').read_text())
    assert cfg['dataset'] == digest(l.DATA.read_bytes())
    assert cfg['plan'] == digest((REPLAY / 'paired_protocol.md').read_bytes())
    convs, _ = l.load_convs()
    design = json.loads((folder / 'design.json').read_text())
    replies = l.load_jsonl(folder / 'responses.jsonl')
    resp = {r['key']: r for r in replies}
    assert len(convs) == 10 and len(design) == 5610
    assert len(resp) == len(replies) == 5570
    assert set(resp) == {r['key'] for r in design}
    rows = {}
    for r in design:
        cid, i, a = r['cid'], r['qi'], r['arm']
        c = convs[cid]
        q, g = c['qs'][i], c['golds'][i]
        store = c['turns'][-50:]
        candidates = c['turns'] if a == 'support' else store
        turns = [t for t in candidates if t.cites.intersection(r['ids'])]
        assert [next(iter(t.cites)) for t in turns] == r['ids']
        assert len(turns) == (1 if a == 'support' else 5)
        if a == 'recency':
            assert turns == store[-5:]
        assert r['hit'] == (q['evidence'] in r['ids'])
        prompt = l.make_prompt(q['question'], turns, c['dates'])
        assert digest(l.request_body(model, prompt)) == r['key']
        assert 0 < resp[r['key']]['tokens'] <= 1952
        pred = resp[r['key']]['pred']
        norm = l.normalize_answer(pred)
        row = rows.setdefault((cid, i), {})
        assert a not in row
        row[a] = dict(hit=int(r['hit']), f1=l.locomo_f1(pred, g, q['category']),
                      exact=int(bool(norm) and norm == l.normalize_answer(str(g))))
    assert len(rows) == 1122 and all(set(x) == set(arms) for x in rows.values())
    for a, metric, cid, n, total in json.loads((REPLAY / 'reader_totals.json').read_text()):
        vals = [x[a][metric] for (j, _), x in rows.items() if j == cid]
        assert len(vals) == n and abs(sum(vals) - total) < 1e-9
    for (cid, i), row in rows.items():
        c = convs[cid]
        present = any(c['qs'][i]['evidence'] in t.cites for t in c['turns'][-50:])
        hits = row['dense']['hit'] + 2 * row['recency']['hit']
        assert present or hits == 0
        row['cell'] = CELLS[1 + hits] if present else 'absent'
    return rows


def analyze(rows):
    ids = np.array([c for c, _ in rows])
    sizes = np.bincount(ids)
    rng = random.Random(2)
    draws = np.array([[rng.randrange(10) for _ in range(10)] for _ in range(2000)])

    def stats(diff):
        sums = np.bincount(ids, weights=diff * 100)
        boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        loo = (sums.sum() - sums) / (sizes.sum() - sizes)
        return dict(points=sums.sum()/sizes.sum(), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                    equal_conversation=np.mean(sums/sizes), omit_one_range=[min(loo), max(loo)])

    report = {}
    old = json.loads((REPLAY / 'reader_results.json').read_text())['metrics']['dense']
    for metric in ('f1', 'exact'):
        contrasts, cells = {}, {}
        differences = {}
        for a in ('bm25', 'fusion', 'recency'):
            diff = np.array([r['dense'][metric]-r[a][metric] for r in rows.values()])
            contrasts[a] = stats(diff)
            differences[a] = diff
        diff = differences['recency']
        overall = contrasts['recency']
        for field in ('diff', 'ci95'):
            np.testing.assert_allclose(overall['points' if field == 'diff' else field],
                                       100*np.array(old[metric][field]), atol=1e-9)
        for cell in CELLS:
            mask = np.array([r['cell'] == cell for r in rows.values()])
            cells[cell] = dict(n=int(mask.sum()),
                               counts=np.bincount(ids[mask], minlength=10).tolist(),
                               sums=np.bincount(ids[mask], weights=diff[mask], minlength=10).tolist(), within=100*diff[mask].mean() if mask.any() else None,
                               contribution=stats(diff*mask))
        assert sum(x['n'] for x in cells.values()) == 1122
        assert abs(sum(x['contribution']['points'] for x in cells.values())-overall['points']) < 1e-9
        report[metric] = dict(dense_minus=contrasts, partition=cells)
    return report


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    print(json.dumps(analyze(collect(Path(sys.argv[1]))), indent=2, allow_nan=False))
