"""Count reader outcomes separately for each dataset, store and selector."""

import json
from statistics import mean
from collections import Counter
from pathlib import Path


def stats(rows, labels):
    by = {(x["dataset"], x["i"], x["k"], x["method"]): x for x in rows}
    if len(by) != len(rows) or len(rows) != 1488:
        raise ValueError("Duplicate or missing rows")
    out = {}
    for source, k, n in [("persona", 50, 86), ("persona", 100, 86), ("babi", 10, 200)]:
        for method in ["dense", "bm25", "fusion", "recent"]:
            sample = [by[source, i, k, method] for i in range(n)]
            result = {
                key: sum(r[key] or 0 for r in sample)
                for key in ["hit", "exact", "unknown"]
            }
            result["missing"] = sum(r["exact"] is None for r in sample)
            if source == "persona":
                result["component_exact_pct"] = round(
                    100
                    * mean(
                        mean(r["exact"] or 0 for r in sample if labels[r["i"]] == g)
                        for g in set(labels)
                    ),
                    3,
                )
            out[source + str(k) + "_" + method] = result
    return out


if __name__ == "__main__":
    root = Path(__file__).parent
    labels = json.loads((root / "semantic.json").read_text())["0.95"]["labels"]
    print(
        json.dumps(
            stats(json.loads((root / "downstream.json").read_text()), labels), indent=2
        )
    )
