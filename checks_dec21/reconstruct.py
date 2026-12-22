"""Retrieve with stored unit vectors ordered question first, then messages."""

import json, hashlib, re
import numpy as np


def words(t):
    return re.findall(r"\w+", str(t).casefold())


def groups(data, x, threshold):
    from collections import defaultdict

    owners = defaultdict(set)
    for i, (q, ms, _, _) in enumerate(data):
        for m in [q] + ms:
            k = tuple(re.findall("[a-z0-9]+", m.casefold()))
            if k:
                owners[k].add(i)
        owners[("template", re.sub(r"\d+", "#", q.casefold()))].add(i)
    root = list(range(len(data)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    def merge(i, j):
        a, b = find(i), find(j)
        root[max(a, b)] = min(a, b)

    for ids in owners.values():
        for i in ids:
            merge(i, min(ids))
    sim = x @ x.T
    edges = np.argwhere(np.triu(sim >= threshold, 1))
    for a, b in edges:
        merge(int(a), int(b))
    return [find(i) for i in range(len(data))], len(edges)


import tarfile
from collections import Counter
from math import log


def stories(src):
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
    )
    with tarfile.open(src) as a:
        for line in a.extractfile(
            "tasks_1-20_v1-2/en/qa1_single-supporting-fact_test.txt"
        ):
            i, text = line.decode().strip().split(" ", 1)
            if i == "1":
                ms = {}
            if "?" not in text:
                ms[i] = text
            elif i == "15":
                q, ans, e = text.split("\t")
                assert len(ms) == 10
                yield q.strip(), list(ms.values()), list(ms).index(e), ans


def bm25(q, ms):
    # Okapi with rank-bm25 default idf floor
    docs = [Counter(words(m)) for m in ms]
    df = Counter(w for doc in docs for w in doc)
    n = len(ms)
    avg = sum(sum(doc.values()) for doc in docs) / n
    idf = {w: log((n - count + 0.5) / (count + 0.5)) for w, count in df.items()}
    floor = 0.25 * sum(idf.values()) / len(idf)
    return np.array(
        [
            sum(
                (idf[w] if idf[w] >= 0 else floor)
                * doc[w]
                * 2.5
                / (doc[w] + 1.5 * (0.25 + 0.75 * sum(doc.values()) / avg))
                for w in words(q)
                if w in doc
            )
            for doc in docs
        ]
    )


def rank(scores):
    return np.argsort(-scores, kind="stable")


def select(q, ms, dense):
    lexical = bm25(q, ms)
    fusion = sum(1 / (61 + np.argsort(rank(v))) for v in (dense, lexical))
    return dict(
        dense=rank(dense)[:5],
        bm25=rank(lexical)[:5],
        fusion=rank(fusion)[:5],
        recent=np.arange(len(ms) - 5, len(ms)),
    )


def cluster(data, v, cutoff=0.95):
    n = len(data)
    assert v.shape[:2] == (n, 101)
    x = v[:, 1:].reshape(-1, v.shape[-1])
    base, _ = groups(data, v[:, 0], cutoff)
    for i in range(n):
        sim = (v[i, 1:] @ x.T).reshape(100, n, 100).max(axis=(0, 2))
        for j in np.where(sim >= cutoff)[0]:
            lo, hi = sorted((base[i], base[j]))
            base = [lo if g == hi else g for g in base]
    loads = [0] * 5
    maps = {}
    for g in sorted(set(base), key=lambda g: (-base.count(g), g)):
        j = loads.index(min(loads))
        loads[j] += base.count(g)
        maps[g] = j
    return base, [maps[g] for g in base]
