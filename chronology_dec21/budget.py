"""Exploratory paired storage sweep. No text or per-question identifiers exported."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

from replay import SOURCE, choose, prepare, rank

HERE = Path(__file__).resolve().parent
CAPS = (5, 10, 25, 50, 100, 200, 300, 400, 500, None)
METHODS = ('held', 'fits5', 'recent', 'dense', 'bm25', 'dense10', 'bm25_10', 'turns')


def tokenize(text):
    return re.findall('[a-z0-9]+', text.lower())


def evaluate(text, targets, scores, query):
    """Targets use absolute positions, including labels later than the cutoff."""
    n = len(text)
    tokens = list(map(tokenize, text))
    result = []
    for cap in CAPS:
        start = max(0, n - cap) if cap else 0
        held = min(targets) >= start and max(targets) < n
        recent = held and min(targets) >= n - 5
        dense = sparse = n + 11
        if held:
            # The worst-ranked required turn determines complete recall.
            required = np.array(sorted(targets)) - start
            dense = rank(scores[start:])[required].max()
            bm = BM25Okapi(tokens[start:], k1=1.5, b=.75, epsilon=.25)
            sparse = rank(bm.get_scores(tokenize(query)))[required].max()
        result.append([held, held and len(targets) <= 5, recent, dense <= 5,
                       sparse <= 5, dense <= 10, sparse <= 10, n - start])
    return np.array(result, dtype=int)


def changes(before, after):
    return dict(gained=int(((after == 1) & (before == 0)).sum()),
                lost=int(((after == 0) & (before == 1)).sum()))


def summarize(values):
    totals = values.sum(axis=0)
    report = {}
    for i, cap in enumerate(CAPS):
        row = dict(zip(METHODS, totals[i].tolist()))
        for method in ('dense', 'bm25'):
            j = METHODS.index(method)
            row[method + '_to_full'] = changes(values[:, i, j], values[:, -1, j])
            if i:
                row[method + '_from_previous'] = changes(values[:, i-1, j], values[:, i, j])
        report[str(cap or 'full')] = row
    return report


def run(folder):
    raw = (folder / 'longmemeval_s_cleaned.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Unexpected dataset')
    source = [x for x in json.loads(raw) if not x['question_id'].endswith('_abs')]
    vocabulary = {x['question'] for x in source}
    vocabulary.update(t['role'] + ': ' + t['content'] for x in source
                      for s in x['haystack_sessions'] for t in s)
    lookup = {t: i for i, t in enumerate(sorted(vocabulary))}
    with np.load(folder / 'mpnet_embeddings.npz', allow_pickle=False) as z:
        vectors = z['vectors']
    if len(vectors) != len(lookup) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError('Unexpected embedding cache')
    digest = hashlib.sha256(vectors.tobytes()).hexdigest()
    if digest != "88469f89edafccd231f2bbe13bbe4f20a2ddf3026408644f0c6e75f851bbec77":
        raise ValueError('Wrong frozen MPNet vectors')
    rows = []
    for x in source:
        text, targets, end, hashes = prepare(x)
        q = x['question']
        scores = np.einsum('ij,j->i', vectors[[lookup[t] for t in text[:end]]],
                           vectors[lookup[q]], dtype=np.float64)
        rows.append((x['question_id'], hashes, evaluate(text[:end], targets, scores, q)))
    available = [r for r in rows if r[2][-1, 0]]
    assert len(rows) == 470 and len(available) == 430
    summary = summarize(np.stack([r[2] for r in rows]))
    old = json.loads((HERE / 'results.json').read_text())['truncated']['hits']
    for cap, store in [('50', 'fifo'), ('full', 'full')]:
        for method in ('recent', 'dense', 'bm25'):
            assert summary[cap][method] == old[store + '_' + method]
    # Post hoc contrast: expand storage or display from the same starting point.
    i = CAPS.index(400)
    strategies = {}
    values = np.stack([r[2] for r in rows])
    for method, wide in [('dense', 'dense10'), ('bm25', 'bm25_10')]:
        strategies[method] = changes(values[:, -1, METHODS.index(method)],
                                     values[:, i, METHODS.index(wide)])
    cohorts = []
    for salt in range(100):
        sample = choose(available, str(salt) + '/')
        totals = np.stack([r[2] for r in sample]).sum(axis=0)
        cohorts.append(dict(n=len(sample), dense=totals[:, 3].tolist(), bm25=totals[:, 4].tolist(),
                            dense10=totals[:, 5].tolist(), bm25_10=totals[:, 6].tolist()))
    return dict(source_sha256=SOURCE, vectors_sha256=digest, full5_to_400x10=strategies,
                n=len(rows), budgets=summary, disjoint_orders=cohorts)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
