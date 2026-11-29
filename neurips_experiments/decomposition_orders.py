"""Order dependence of the access / query-awareness decomposition (NAACL round 8; prompted by a
reviewer; post hoc, no prediction stated). Uses stored grids only.
Two-factor design: access (bounded recency buffer vs. keep_all) x selection (recency vs. dense).
  order 1 (paper): access = A(full,dense) - A(bnd,dense);   query = A(bnd,dense) - A(bnd,rec)
  order 2:         query  = A(full,dense) - A(full,rec);    access = A(full,rec) - A(bnd,rec)
  Shapley: average of the two orders; interaction = order-1 access - order-2 access.
Output: results/naacl/decomposition_orders.json"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results"
def dec(fq, fb, bq, bb):
    return {"cells": {"full_dense": fq, "full_recency": fb, "bounded_dense": bq, "bounded_recency": bb},
            "mixed": fq - bb, "order1_access": fq - bq, "order1_query": bq - bb,
            "order2_query": fq - fb, "order2_access": fb - bb,
            "shapley_access": ((fq - bq) + (fb - bb)) / 2, "shapley_query": ((bq - bb) + (fq - fb)) / 2,
            "interaction": (fq - bq) - (fb - bb)}
out = {}
d = json.load(open(R / "neurips" / "study_results.json"))["retention_selection_matrix"]["informative"]
A = lambda r, s: 100 * d[r][s]["recall"]
out["synthetic_informative"] = dec(A("keep_all", "dense"), A("keep_all", "recency"), A("recency", "dense"), A("recency", "recency"))
L = json.load(open(R / "naacl" / "locomo_stream_results.json"))["grid"]
for K in L:
    g = lambda r, s: 100 * L[K][r][s]["recall"]
    out[f"locomo_K{K}"] = dec(g("keep_all", "dense"), g("keep_all", "recency"), g("recency", "dense"), g("recency", "recency"))
sq = R / "neurips" / "squad_stream_results.json"
if sq.exists():
    out["squad_note"] = "see squad_stream_results.json; decomposition not reported in the paper"
json.dump(out, open(R / "naacl" / "decomposition_orders.json", "w"), indent=2)
for k, v in out.items():
    if isinstance(v, dict):
        print(k, {kk: round(vv, 1) for kk, vv in v.items() if kk != "cells"})
