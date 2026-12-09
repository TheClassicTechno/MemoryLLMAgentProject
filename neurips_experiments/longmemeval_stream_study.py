"""Retention vs. retrieval on LongMemEval (onboarding Task 8).

QUESTION
    Do the ceiling and the access/query decomposition found on the synthetic stream, SQuAD and
    LoCoMo also hold on LongMemEval, a benchmark built by other authors that annotates evidence
    at the turn level?

PREDICTIONS
    Pre-registered in neurips_experiments/PREDICTIONS_2026-12.md (Study A, A1-A6), committed
    before this script was first run. Design choices below are copied from that file.

DESIGN
    - Data: LongMemEval-S cleaned (xiaowu0162/longmemeval-cleaned, MIT license),
      data/longmemeval/longmemeval_s_cleaned.json, SHA-256 checked at load.
    - Population: the 470 non-abstention questions (abstention ids end in "_abs").
    - Stream: per question, its haystack sessions sorted by date (stable), flattened into turns
      rendered "role: content". The question is asked after the stream.
    - Evidence: turns flagged has_answer.
    - Primary metric (strict): retained = ALL evidence turns in the buffer; recalled = all in
      the top-k exposed set. Secondary: the single-evidence subset (174 questions), and ANY
      evidence turn retained/recalled.
    - Retention: keep_all, recency, random (study.retain), frequency (retention_ext.frequency_fast,
      tested identical to study.retain), future_oracle (retention_ext, PRIVILEGED; B1 check).
    - Selection: random, recency, jaccard, dense (study.select), oracle (retention_ext.oracle_select_multi).
      k = 5. Dense: all-mpnet-base-v2 on MPS (reproduces results/neurips/embeddings.npz exactly);
      the model truncates inputs at 384 word pieces, so long turns are embedded by their prefix.
    - Budgets K in {25, 50, 100, 200}; headline K = 50.
    - Independent unit: the question (each has its own stream). Percentile bootstrap over
      questions, 2000 resamples, paired for contrasts. Seed 20261208.
USAGE
    python neurips_experiments/longmemeval_stream_study.py embed   # ~1 h, caches vectors in data/
    python neurips_experiments/longmemeval_stream_study.py grid    # writes results/extensions/
OUTPUT
    results/extensions/longmemeval_stream_results.json and ..._records.jsonl (refuses to overwrite)
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
import retention_ext as rx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "longmemeval" / "longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
EMB_CACHE = ROOT / "data" / "longmemeval" / "mpnet_embeddings.npz"
OUT_DIR = ROOT / "results" / "extensions"
OUT = OUT_DIR / "longmemeval_stream_results.json"
OUT_REC = OUT_DIR / "longmemeval_stream_records.jsonl"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SEED = 20261208
K_GRID = [25, 50, 100, 200]
K_HEADLINE = 50
K_RETRIEVAL = 5
RETENTIONS = ["keep_all", "recency", "random", "frequency", "future_oracle"]
SELECTIONS = ["random", "recency", "jaccard", "dense", "oracle"]
N_BOOT = 2000


class Turn:
    __slots__ = ("fact_id", "content", "timestamp", "fact_type")

    def __init__(self, i, content):
        self.fact_id = i
        self.content = content
        self.timestamp = i
        self.fact_type = "turn"


def load():
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit("dataset checksum mismatch")
    return json.loads(raw)


def build(data):
    qs = []
    for x in data:
        if x["question_id"].endswith("_abs"):
            continue
        order = sorted(range(len(x["haystack_sessions"])), key=lambda i: x["haystack_dates"][i])
        turns, ev = [], []
        for si in order:
            for t in x["haystack_sessions"][si]:
                if t.get("has_answer"):
                    ev.append(len(turns))
                turns.append(Turn(len(turns), f"{t['role']}: {t['content']}"))
        assert ev, x["question_id"]
        qs.append({"qid": x["question_id"], "type": x["question_type"], "question": x["question"],
                   "turns": turns, "evidence": ev})
    return qs


def all_texts(qs):
    return sorted({t.content for q in qs for t in q["turns"]} | {q["question"] for q in qs})


def embed():
    from sentence_transformers import SentenceTransformer
    qs = build(load())
    texts = all_texts(qs)
    print(f"{len(qs)} questions, {len(texts)} unique texts", flush=True)
    model = SentenceTransformer(MODEL_NAME, device="mps")
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    np.savez(EMB_CACHE, texts=np.array(texts, dtype=object), vectors=vecs.astype(np.float32))
    print(f"wrote {EMB_CACHE}")


def retain_rule(rule, turns, K, rng, evidence):
    if rule == "frequency":
        return rx.frequency_fast(turns, K)
    if rule == "future_oracle":
        return rx.future_oracle(turns, K, [set(evidence)])
    return study.retain(rule, turns, K, rng)


def select_rule(rule, buf, query, rng, evidence):
    if rule == "oracle":
        return rx.oracle_select_multi(buf, evidence, K_RETRIEVAL)
    return study.select(rule, buf, query, K_RETRIEVAL, -1, rng)


def run_cell(qs, ret, sel, K):
    rng = random.Random(SEED)
    rows = []
    for q in qs:
        buf = retain_rule(ret, q["turns"], K, rng, q["evidence"])
        exp = select_rule(sel, buf, q["question"], rng, q["evidence"])
        b, e, ev = {t.fact_id for t in buf}, {t.fact_id for t in exp}, set(q["evidence"])
        rows.append((int(ev <= b), int(ev <= e), int(bool(ev & b)), int(bool(ev & e))))
    return np.array(rows, dtype=np.int8)  # cols: ret_all, rec_all, ret_any, rec_any


_IDX: dict[int, np.ndarray] = {}


def boot_idx(n):
    """Bootstrap resample indices for a population of size n, fixed by the seed."""
    if n not in _IDX:
        _IDX[n] = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    return _IDX[n]


def ci(v):
    s = v[boot_idx(len(v))].mean(axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def pdiff(a, b):
    d = a.astype(float) - b.astype(float)
    return {"diff": float(d.mean()), "ci95": ci(d)}


def main_grid():
    for p in (OUT, OUT_REC):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    qs = build(load())
    z = np.load(EMB_CACHE, allow_pickle=True)
    study._EMB = dict(zip(z["texts"], z["vectors"]))
    missing = [t for t in all_texts(qs) if t not in study._EMB]
    assert not missing, f"{len(missing)} texts missing from embedding cache"
    study.tokenize = functools.lru_cache(maxsize=None)(study.tokenize)  # same function, memoized
    n = len(qs)
    single = np.array([len(q["evidence"]) == 1 for q in qs])
    types = sorted({q["type"] for q in qs})
    print(f"{n} questions ({single.sum()} single-evidence), "
          f"{sum(len(q['evidence']) > K_RETRIEVAL for q in qs)} with more than k={K_RETRIEVAL} evidence turns",
          flush=True)

    out = {"config": {
        "dataset": "LongMemEval-S cleaned (xiaowu0162/longmemeval-cleaned, MIT)", "sha256": SHA256,
        "n_questions": n, "n_single_evidence": int(single.sum()),
        "n_more_evidence_than_k": int(sum(len(q["evidence"]) > K_RETRIEVAL for q in qs)),
        "turns_per_stream": {"min": min(len(q["turns"]) for q in qs), "max": max(len(q["turns"]) for q in qs),
                             "median": float(np.median([len(q["turns"]) for q in qs]))},
        "k_grid": K_GRID, "k_headline": K_HEADLINE, "k_retrieval": K_RETRIEVAL,
        "retentions": RETENTIONS, "selections": SELECTIONS, "dense_model": MODEL_NAME,
        "dense_device": "mps", "seed": SEED, "n_boot": N_BOOT,
        "independent_unit": "question; percentile bootstrap over questions",
        "metric_primary": "strict: all evidence turns retained / in top-k",
        "privileged": ["future_oracle", "oracle (selection)"],
        "preregistration": "neurips_experiments/PREDICTIONS_2026-12.md (Study A)",
    }, "grid": {}, "contrasts": {}, "by_type_headline": {}}
    cells, violations = {}, []
    with OUT_REC.open("w") as fh:
        for K in K_GRID:
            out["grid"][str(K)] = {}
            for ret in RETENTIONS:
                out["grid"][str(K)][ret] = {}
                for sel in SELECTIONS:
                    a = run_cell(qs, ret, sel, K)
                    cells[(K, ret, sel)] = a
                    if (a[:, 1] > a[:, 0]).any() or (a[:, 3] > a[:, 2]).any():
                        violations.append([K, ret, sel])
                    out["grid"][str(K)][ret][sel] = {
                        "recall": float(a[:, 1].mean()), "recall_ci95": ci(a[:, 1]),
                        "retention": float(a[:, 0].mean()), "retention_ci95": ci(a[:, 0]),
                        "recall_any": float(a[:, 3].mean()), "retention_any": float(a[:, 2].mean()),
                        "recall_single": float(a[single, 1].mean()),
                        "retention_single": float(a[single, 0].mean()),
                    }
                    for q, r in zip(qs, a.tolist()):
                        fh.write(json.dumps({"qid": q["qid"], "K": K, "retention_rule": ret, "selection": sel,
                                             "ret_all": r[0], "rec_all": r[1], "ret_any": r[2], "rec_any": r[3]}) + "\n")
                g = out["grid"][str(K)][ret]
                print(f"K={K:<4}{ret:<14}" + "".join(f"{g[s]['recall']*100:7.1f}" for s in SELECTIONS)
                      + f"   ret={g['oracle']['retention']*100:5.1f}", flush=True)
    out["ceiling_check"] = {"n_cells": len(cells), "violations": violations}
    assert not violations, violations

    for K in K_GRID:
        c = lambda r, s, col=1: cells[(K, r, s)][:, col]
        res = {}
        for name, mask in (("all", slice(None)), ("single_evidence", single)):
            m = lambda r, s: c(r, s)[mask]
            mixed = pdiff(m("keep_all", "dense"), m("recency", "recency"))
            acc, qry = pdiff(m("keep_all", "dense"), m("recency", "dense")), pdiff(m("recency", "dense"), m("recency", "recency"))
            acc_r, qry_r = pdiff(m("keep_all", "recency"), m("recency", "recency")), pdiff(m("keep_all", "dense"), m("keep_all", "recency"))
            res[name] = {
                "mixed_keepall_dense_vs_recency_recency": mixed,
                "paper_order": {"access": acc, "query_awareness": qry},
                "reverse_order": {"access": acc_r, "query_awareness": qry_r},
                "shapley": {"access": (acc["diff"] + acc_r["diff"]) / 2, "query_awareness": (qry["diff"] + qry_r["diff"]) / 2},
                "dense_vs_jaccard_keep_all": pdiff(m("keep_all", "dense"), m("keep_all", "jaccard")),
                "dense_vs_oracle_keep_all": pdiff(m("keep_all", "dense"), m("keep_all", "oracle")),
                "dense_vs_oracle_recency": pdiff(m("recency", "dense"), m("recency", "oracle")),
                "future_oracle_minus_best_online_retention": max(
                    0.0, float(cells[(K, "future_oracle", "oracle")][:, 0][mask].mean()) - max(
                        float(cells[(K, r, "oracle")][:, 0][mask].mean()) for r in ("recency", "random", "frequency"))),
            }
        out["contrasts"][str(K)] = res
    for t in types:
        mask = np.array([q["type"] == t for q in qs])
        out["by_type_headline"][t] = {"n": int(mask.sum()), **{
            f"{r}+{s}": {"recall": float(cells[(K_HEADLINE, r, s)][mask, 1].mean()),
                          "retention": float(cells[(K_HEADLINE, r, s)][mask, 0].mean())}
            for r, s in (("recency", "dense"), ("recency", "recency"), ("keep_all", "dense"))}}

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    for K in K_GRID:
        r = out["contrasts"][str(K)]["all"]
        print(f"K={K}: mixed {r['mixed_keepall_dense_vs_recency_recency']['diff']*100:+.1f} | paper order: access "
              f"{r['paper_order']['access']['diff']*100:+.1f} query {r['paper_order']['query_awareness']['diff']*100:+.1f}"
              f" | reverse: access {r['reverse_order']['access']['diff']*100:+.1f}")


if __name__ == "__main__":
    {"embed": embed, "grid": main_grid}[sys.argv[1]]()
