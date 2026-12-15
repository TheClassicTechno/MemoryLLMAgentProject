"""Per-conversation and leave-one-conversation-out (LOCO) sensitivity for the LoCoMo headline numbers.

QUESTION (NAACL round 3; plan: idss-backend/NAACL/cross_paper_plan.md, E7c)
    With only 10 conversations, do the K=50 headline contrasts and the
    coverage figures depend on any single conversation?

PREDICTION (written before running)
    Access term > query-awareness term in all 10 LOCO folds at K=50;
    matched-budget observation recall > raw-turn recall (dense) in >= 9/10
    conversations.
WEAKENING
    If any LOCO fold flips access vs. query, the ordering is reported as
    dependent on a single conversation.

No model calls. Reuses locomo_stream_study (build, run_cell, retain, budgets)
unchanged and the stored judge labels (results/naacl/locomo_provenance_raw.jsonl).
Regression check: the pooled values reproduce locomo_stream_results.json.
OUTPUT results/naacl/locomo_per_conversation.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import locomo_stream_study as ls  # noqa: E402
import study  # noqa: E402
from study import retain  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "naacl" / "locomo_per_conversation.json"
STREAM = ROOT / "results" / "naacl" / "locomo_stream_results.json"
RAW_JUDGE = ROOT / "results" / "naacl" / "locomo_provenance_raw.jsonl"
K = 50


def recall(rows, idx=1):
    return sum(r[idx] for r in rows) / len(rows)


def pooled_over(cells, keys, idx=1):
    vals = [r[idx] for k in keys for r in cells[k]]
    return sum(vals) / len(vals)


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    convs, _ = ls.build(json.loads(ls.DATA.read_text()))

    from sentence_transformers import SentenceTransformer
    texts = sorted({t.content for c in convs for t in c["turns"]}
                   | {o.content for c in convs for o in c["obs"]}
                   | {q["question"] for c in convs for q in c["qs"]})
    model = SentenceTransformer(ls.MODEL_NAME)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    study._EMB = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, vecs)}

    # Cells exactly as in locomo_stream_study.main (same seeds, same call order per cell)
    ka_dense = ls.run_cell(convs, "keep_all", "dense", K, ls.SEED)
    rec_dense = ls.run_cell(convs, "recency", "dense", K, ls.SEED)
    rec_rec = ls.run_cell(convs, "recency", "recency", K, ls.SEED)
    rng = random.Random(ls.SEED)
    budgets = {c["cid"]: sum(ls.ntok(t.content) for t in retain("recency", c["turns"], K, rng)) for c in convs}
    obs_dense = ls.run_cell(convs, "recency", "dense", K, ls.SEED, memory="obs", token_budgets=budgets)
    obs_all = ls.run_cell(convs, "keep_all", "oracle", 0, ls.SEED, memory="obs", token_budgets=None)

    # Regression against the stored pooled values
    stored = json.loads(STREAM.read_text())
    c50 = stored["contrasts"][str(K)]
    keys = sorted(ka_dense)
    check = {
        "access": (pooled_over(ka_dense, keys) - pooled_over(rec_dense, keys),
                   c50["access_keepall_dense_vs_recency_dense"]["diff"]),
        "query": (pooled_over(rec_dense, keys) - pooled_over(rec_rec, keys),
                  c50["query_awareness_recency_dense_vs_recency_recency"]["diff"]),
        "obs_minus_raw": (pooled_over(obs_dense, keys) - pooled_over(rec_dense, keys),
                          stored["compressed"][str(K)]["obs_minus_raw_dense"]["diff"]),
        "obs_coverage": (pooled_over(obs_all, keys, 0),
                         stored["compressed"]["keep_all_evidence_coverage"]["retention"]),
    }
    reg = {k: {"recomputed": a, "stored": b, "ok": abs(a - b) < 1e-9} for k, (a, b) in check.items()}
    assert all(v["ok"] for v in reg.values()), reg

    # Judge-based coverage per conversation (stored labels, no calls)
    judge = {}
    for line in RAW_JUDGE.read_text().splitlines():
        r = json.loads(line)
        if not r.get("ok"):
            continue
        judge.setdefault(r["cid"], []).append(int(bool((r.get("parsed") or {}).get("ids"))))

    per_conv = []
    for cid in keys:
        per_conv.append({
            "cid": cid, "n_questions": len(ka_dense[cid]),
            "access": recall(ka_dense[cid]) - recall(rec_dense[cid]),
            "query": recall(rec_dense[cid]) - recall(rec_rec[cid]),
            "obs_minus_raw_dense": recall(obs_dense[cid]) - recall(rec_dense[cid]),
            "obs_recall_dense": recall(obs_dense[cid]), "raw_recall_dense": recall(rec_dense[cid]),
            "provenance_coverage": recall(obs_all[cid], 0),
            "judge_coverage": float(np.mean(judge[cid])) if cid in judge else None,
            "n_judged": len(judge.get(cid, [])),
        })

    loco = []
    for drop in keys:
        ks = [k for k in keys if k != drop]
        jl = [x for k in ks for x in judge.get(k, [])]
        loco.append({
            "dropped_cid": drop,
            "access": pooled_over(ka_dense, ks) - pooled_over(rec_dense, ks),
            "query": pooled_over(rec_dense, ks) - pooled_over(rec_rec, ks),
            "obs_minus_raw_dense": pooled_over(obs_dense, ks) - pooled_over(rec_dense, ks),
            "provenance_coverage": pooled_over(obs_all, ks, 0),
            "judge_coverage": float(np.mean(jl)),
        })

    def rng_of(field, rows):
        v = [r[field] for r in rows if r[field] is not None]
        return {"min": min(v), "max": max(v)}

    summary = {
        "per_conversation_ranges": {f: rng_of(f, per_conv) for f in
                                    ("access", "query", "obs_minus_raw_dense", "provenance_coverage", "judge_coverage")},
        "n_conversations_access_gt_query": sum(r["access"] > r["query"] for r in per_conv),
        "n_conversations_obs_gt_raw": sum(r["obs_minus_raw_dense"] > 0 for r in per_conv),
        "loco_ranges": {f: rng_of(f, loco) for f in
                        ("access", "query", "obs_minus_raw_dense", "provenance_coverage", "judge_coverage")},
        "n_loco_folds_access_gt_query": sum(r["access"] > r["query"] for r in loco),
        "n_loco_folds_obs_gt_raw": sum(r["obs_minus_raw_dense"] > 0 for r in loco),
        "prediction": "access > query in 10/10 LOCO folds; obs > raw in >= 9/10 conversations",
    }
    out = {"config": {"K": K, "seed": ls.SEED, "k_retrieval": ls.K_RETRIEVAL, "dense_model": ls.MODEL_NAME,
                      "source_script": "locomo_stream_study.py (unchanged)",
                      "judge_labels": RAW_JUDGE.name + " (1 malformed response excluded: cid 3, qi 54)"},
           "regression_check": reg, "per_conversation": per_conv, "loco": loco, "summary": summary}
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=1))
    for r in per_conv:
        print({k: (round(v * 100, 1) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
