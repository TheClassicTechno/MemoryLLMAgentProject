"""Paired component bootstraps, giving each component equal weight."""

from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_text())


def paired(x, ids):
    groups = np.unique(ids)
    if len(x) != len(ids) or len(groups) < 2:
        raise ValueError("invalid groups")
    vals = np.array([np.mean(x[np.array(ids) == g]) for g in groups], dtype=float)
    draws = (
        np.random.default_rng(20261221).choice(vals, (10000, len(vals))).mean(axis=1)
    )
    return [
        round(float(v) * 100, 3)
        for v in [
            vals.mean(),
            *np.quantile(draws, [0.025, 0.975]),
            *np.quantile((vals.sum() - vals) / (len(vals) - 1), [0, 1]),
        ]
    ]


def summary(rows, ids, lo, hi, indices):
    lookup = {(r["i"], r["method"], r["k"]): r for r in rows}
    if len(lookup) != len(rows) or len(ids) != len(indices):
        raise ValueError("panel mismatch")
    out = {}
    for method in ("dense", "bm25", "fusion", "recent"):
        arms = []
        for k in (lo, hi):
            arms.append(
                np.array(
                    [
                        [
                            lookup[i, method, k][metric]
                            for metric in ("hit", "exact", "unknown")
                        ]
                        for i in indices
                    ]
                )
            )
        if not np.isin(arms, [0, 1]).all():
            raise ValueError("invalid outcome")
        out[method] = dict(
            counts=[a.sum(axis=0).tolist() for a in arms],
            exact_delta=paired((arms[1] - arms[0])[:, 1], ids),
        )
    return out


def report():
    root = HERE.parent / "checks_dec21"
    scores = [r for r in read(root / "downstream.json") if r["dataset"] == "persona"]
    out = {
        c: summary(scores, d["labels"], 50, 100, range(86))
        for c, d in read(root / "semantic.json").items()
    }
    for name, start in [("static", 0), ("updated", 1)]:
        ix = range(start, 200, 2)
        out[name] = summary(
            read(HERE / "synthetic_scores.json"), [i // 10 for i in ix], 25, 50, ix
        )
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
