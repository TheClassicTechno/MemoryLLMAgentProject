"""Study G, POST HOC (written 2026-12-17 after reading the primary results): lenient rescoring.

Why: the pre-registered scorer is exact match after normalize(). For event slots the reader often
repeats the whole fact ("The query is queued."), which exact match scores as "other". Here an answer
counts as *current* if its normalized tokens contain the new value and not the old one, *stale* if
they contain the old value and not the new one, *both* if both, else the primary outcome
(abstain/other). The primary (pre-registered) results in update_study.json are unchanged and remain
the reported verdicts; this file is a robustness check, labelled post hoc wherever it is used.
Same bootstrap as the primary analysis (update_study.boot).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import update_study as U  # noqa: E402
from llm_answer_study import normalize  # noqa: E402

OUT = U.OUT.with_name("update_study_posthoc_lenient.json")


def lenient(r):
    toks = normalize(r["prediction"]).split()
    has_new = normalize(r["new"]) in toks
    has_old = bool(r["old"]) and normalize(r["old"]) in toks
    if has_new and not has_old:
        return "current"
    if has_old and not has_new:
        return "stale"
    if has_new and has_old:
        return "both"
    return r["outcome"] if r["outcome"] in ("abstain", "other") else "other"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    recs = [json.loads(l) for l in U.OUT_REC.read_text().splitlines()]
    for r in recs:
        r["primary_outcome"], r["outcome"] = r["outcome"], lenient(r)
    res = U.summarize(recs)
    for c in res["G1"]:
        rs = [r for r in recs if r["part"] == "G1" and r["condition"] == c]
        res["G1"][c]["both"] = sum(r["outcome"] == "both" for r in rs) / len(rs)
    res["note"] = "POST HOC lenient rescoring; see module docstring. Not the pre-registered result."
    with OUT.open("x") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({"G1": res["G1"], **{p: {k: res[p][k] for k in ("mixed", "access", "query_awareness")}
                                          for p in ("G2", "G2_ordinary")}}, indent=1))


if __name__ == "__main__":
    main()
