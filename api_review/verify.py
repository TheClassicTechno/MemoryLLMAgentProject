"""Offline verification of published counts. No model requests."""

from pathlib import Path
import json
from statistics import mean
from collections import Counter
from math import comb
import random


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def ci(d):
    rng = random.Random(20261221)
    vals = sorted(sum(rng.choices(d, k=len(d))) * 100 / len(d) for _ in range(10000))
    return [round(x, 2) for x in (100 * mean(d), vals[249], vals[9749])]


def exact(a, b):
    n = a + b
    return min(1, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def memory():
    m = load("outcomes")
    by = {(r["i"], r["method"]): r for r in m}
    assert len(by) == len(m) == 258
    result = {
        k: {
            v: sum(r[v] for r in m if r["method"] == k)
            for v in ("hit", "exact", "unknown")
        }
        for k in ("fifo", "full", "recent")
    }
    assert [result[k]["hit"] for k in ("fifo", "full", "recent")] == [44, 83, 7]
    d = [by[i, "full"]["exact"] - by[i, "fifo"]["exact"] for i in range(86)]
    result.update(
        full_only=d.count(1),
        fifo_only=d.count(-1),
        paired_p=exact(d.count(1), d.count(-1)),
        delta_pp=ci(d),
    )
    return result


out = memory()
assert [out[k]["exact"] for k in ("full", "fifo", "recent")] == [14, 7, 2]
assert (
    out["full_only"] == 7
    and out["fifo_only"] == 0
    and out["delta_pp"] == [8.14, 3.49, 13.95]
)
sub = [r for r in load("outcomes") if r["disjoint"]]
assert len(sub) == 168
assert [
    sum(r["exact"] for r in sub if r["method"] == k) for k in ("full", "fifo", "recent")
] == [10, 5, 1]
print(out)
