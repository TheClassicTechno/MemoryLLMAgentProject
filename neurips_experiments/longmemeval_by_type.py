"""Study F (PREDICTIONS_2026-12.md): matched-access decomposition by LongMemEval question type.

Reads the committed per-question records of Study A and splits the mixed contrast
(keep_all+dense vs recency+recency) into access and query awareness at matched access, per question
type and budget. Bootstrap and difference code are imported from longmemeval_stream_study.py, so
the intervals use the same resampling. No retention or retrieval is re-run.

Sanity check first: the all-question contrasts must equal contrasts/<K>/all in the committed JSON.

    python neurips_experiments/longmemeval_by_type.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "neurips_experiments"))
import longmemeval_stream_study as A  # noqa: E402

REC = ROOT / "results" / "extensions" / "longmemeval_stream_records.jsonl"
RES = ROOT / "results" / "extensions" / "longmemeval_stream_results.json"
OUT = ROOT / "results" / "naacl" / "longmemeval_by_type.json"
OUT_CSV = OUT.with_suffix(".csv")
CELLS = (("keep_all", "dense"), ("recency", "dense"), ("recency", "recency"), ("keep_all", "recency"))


def contrasts(c):
    mixed = A.pdiff(c[("keep_all", "dense")], c[("recency", "recency")])
    acc = A.pdiff(c[("keep_all", "dense")], c[("recency", "dense")])
    qry = A.pdiff(c[("recency", "dense")], c[("recency", "recency")])
    acc_r = A.pdiff(c[("keep_all", "recency")], c[("recency", "recency")])
    qry_r = A.pdiff(c[("keep_all", "dense")], c[("keep_all", "recency")])
    return {"n": int(len(c[("keep_all", "dense")])), "mixed": mixed,
            "paper_order": {"access": acc, "query_awareness": qry},
            "shapley": {"access": (acc["diff"] + acc_r["diff"]) / 2,
                        "query_awareness": (qry["diff"] + qry_r["diff"]) / 2},
            "recall": {f"{r}+{s}": float(c[(r, s)].mean()) for r, s in CELLS}}


def main():
    for p in (OUT, OUT_CSV):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    qs = A.build(A.load())
    order = [q["qid"] for q in qs]
    qtype = {q["qid"]: q["type"] for q in qs}
    rec = defaultdict(dict)  # (K, ret, sel) -> qid -> rec_all
    with REC.open() as fh:
        for line in fh:
            r = json.loads(line)
            if (r["retention_rule"], r["selection"]) in CELLS:
                rec[(r["K"], r["retention_rule"], r["selection"])][r["qid"]] = r["rec_all"]
    committed = json.loads(RES.read_text())["contrasts"]

    out = {"design": "neurips_experiments/PREDICTIONS_2026-12.md, Study F",
           "source_records": str(REC.relative_to(ROOT)), "metric": "strict recall (rec_all)",
           "n_boot": A.N_BOOT, "seed": A.SEED, "sanity_max_abs_dev": 0.0, "by_K": {}}
    types = sorted(set(qtype.values()))
    rows = []
    for K in A.K_GRID:
        arr = {cell: np.array([rec[(K, *cell)][q] for q in order], dtype=np.int8) for cell in CELLS}
        allq = contrasts(arr)
        want = committed[str(K)]["all"]
        dev = max(abs(allq["mixed"]["diff"] - want["mixed_keepall_dense_vs_recency_recency"]["diff"]),
                  abs(allq["paper_order"]["access"]["diff"] - want["paper_order"]["access"]["diff"]),
                  abs(allq["paper_order"]["query_awareness"]["diff"]
                      - want["paper_order"]["query_awareness"]["diff"]),
                  *(abs(a - b) for a, b in zip(allq["mixed"]["ci95"],
                                                want["mixed_keepall_dense_vs_recency_recency"]["ci95"])))
        assert dev < 1e-12, (K, dev)
        out["sanity_max_abs_dev"] = max(out["sanity_max_abs_dev"], dev)
        out["by_K"][str(K)] = {"all": allq}
        for t in types:
            mask = np.array([qtype[q] == t for q in order])
            res = contrasts({cell: v[mask] for cell, v in arr.items()})
            out["by_K"][str(K)][t] = res
        for t in ["all"] + types:
            r = out["by_K"][str(K)][t]
            rows.append([K, t, r["n"], *(round(100 * x, 1) for x in (
                r["mixed"]["diff"], *r["mixed"]["ci95"],
                r["paper_order"]["access"]["diff"], *r["paper_order"]["access"]["ci95"],
                r["paper_order"]["query_awareness"]["diff"], *r["paper_order"]["query_awareness"]["ci95"],
                r["shapley"]["access"], r["shapley"]["query_awareness"]))])
    with OUT.open("x") as fh:
        json.dump(out, fh, indent=2)
    with OUT_CSV.open("x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["K", "type", "n", "mixed_pp", "mixed_lo", "mixed_hi", "access_pp", "access_lo",
                    "access_hi", "qaware_pp", "qaware_lo", "qaware_hi", "shapley_access_pp",
                    "shapley_qaware_pp"])
        w.writerows(rows)
    print(f"sanity passed (max dev {out['sanity_max_abs_dev']}); wrote {OUT} and {OUT_CSV}")


if __name__ == "__main__":
    main()
