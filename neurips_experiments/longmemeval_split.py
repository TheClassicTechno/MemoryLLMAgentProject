"""Fixed train / validation / test split of LongMemEval questions for learned retention.

Design: results/learned/prespec/L1_learned_retention.md ("Data split", "Test subsets").
  - 470 non-abstention questions (longmemeval_stream_study.build), split 282 / 94 / 94,
    stratified by question_type with random.Random(20261213) inside each type.
  - Leakage subsets of the test split:
      test_clean:  no evidence text is evidence for any training question;
      test_strict: no evidence text appears anywhere in a training stream.
OUTPUT
    results/learned/longmemeval_split.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import longmemeval_stream_study as L  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "learned" / "longmemeval_split.json"
SEED = 20261213
SIZES = {"train": 282, "validation": 94, "test": 94}


def stratified_split(qs, seed=SEED, sizes=SIZES):
    """Allocate each type's questions to parts in proportion to SIZES (largest remainder),
    shuffled with a single Random(seed), visiting types in sorted order."""
    n = len(qs)
    assert sum(sizes.values()) == n, (sum(sizes.values()), n)
    by_type = defaultdict(list)
    for q in qs:
        by_type[q["type"]].append(q["qid"])
    parts = list(sizes)
    # per-type quotas by largest remainder, then fix totals across types the same way
    quotas = {}
    for t in sorted(by_type):
        m = len(by_type[t])
        exact = {p: m * sizes[p] / n for p in parts}
        q = {p: int(exact[p]) for p in parts}
        for p in sorted(parts, key=lambda p: exact[p] - q[p], reverse=True)[: m - sum(q.values())]:
            q[p] += 1
        quotas[t] = q
    # adjust so part totals match SIZES exactly (move one question between parts within the
    # type with the largest remainder for that move)
    for _ in range(n):
        tot = {p: sum(quotas[t][p] for t in quotas) for p in parts}
        over = [p for p in parts if tot[p] > sizes[p]]
        under = [p for p in parts if tot[p] < sizes[p]]
        if not over:
            break
        po, pu = over[0], under[0]
        t = max((t for t in quotas if quotas[t][po] > 0),
                key=lambda t: len(by_type[t]) * sizes[pu] / n - quotas[t][pu])
        quotas[t][po] -= 1
        quotas[t][pu] += 1
    split = {p: [] for p in parts}
    rng = random.Random(seed)  # one generator, types visited in sorted order
    for t in sorted(by_type):
        ids = sorted(by_type[t])
        rng.shuffle(ids)
        i = 0
        for p in parts:
            split[p] += ids[i:i + quotas[t][p]]
            i += quotas[t][p]
    return {p: sorted(v) for p, v in split.items()}


def leakage_subsets(qs, split):
    by_id = {q["qid"]: q for q in qs}
    train_ev, train_any = set(), set()
    for qid in split["train"]:
        q = by_id[qid]
        train_ev |= {q["turns"][e].content for e in q["evidence"]}
        train_any |= {t.content for t in q["turns"]}
    clean, strict = [], []
    for qid in split["test"]:
        q = by_id[qid]
        ev = {q["turns"][e].content for e in q["evidence"]}
        if not ev & train_ev:
            clean.append(qid)
        if not ev & train_any:
            strict.append(qid)
    return clean, strict


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    qs = L.build(L.load())
    split = stratified_split(qs)
    ids = [i for v in split.values() for i in v]
    assert len(ids) == len(set(ids)) == len(qs) == 470
    clean, strict = leakage_subsets(qs, split)
    types = {q["qid"]: q["type"] for q in qs}
    out = {"design": "results/learned/prespec/L1_learned_retention.md", "seed": SEED, **split,
           "test_clean": clean, "test_strict": strict,
           "counts_by_type": {p: {t: sum(types[i] == t for i in split[p]) for t in sorted(set(types.values()))}
                              for p in split}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x") as fh:
        json.dump(out, fh, indent=2)
    print({p: len(v) for p, v in split.items()}, "test_clean", len(clean), "test_strict", len(strict))
    print(json.dumps(out["counts_by_type"], indent=1))


if __name__ == "__main__":
    main()
