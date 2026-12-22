"""Recompute the matched-window comparison and delete each domain in turn."""

import json
from pathlib import Path
import sys
from natural import dialogs, sample, evaluate


def summarize(rows):
    out = {}
    for drop in [None] + sorted(set(rows)):
        part = [x for k, v in rows.items() if k != drop for x in v]
        common = [x for x in part if x[2]]

        def pair(data):
            return [sum(x[j] for x in data) for j in (0, 1)]

        out[drop or "all"] = dict(
            n=len(part), shared=len(common), overall=pair(part), matched=pair(common)
        )
    return out


if __name__ == "__main__":
    data = [v for d in dialogs(Path(sys.argv[1])) if (v := sample(d))]
    domains = {}
    result = evaluate(data, domains)
    expected = json.loads(Path(__file__).with_name("natural_counts.json").read_text())
    if result != {k: v for k, v in expected.items() if k != "total"}:
        raise ValueError("Counts changed")
    print(json.dumps(summarize(domains), indent=2))
