"""Learned query-blind retention on LongMemEval: validation phase (fit, select, kill test).

Design and predictions: results/learned/prespec/L1_learned_retention.md (committed before this
script). The test split is NOT evaluated here; a separate `test` phase runs once, later, with the
rules frozen from this file's output.

    python neurips_experiments/learned_retention_study.py validation

Steps
  1. Sanity: B1-B3 (recency, random, frequency) on all 470 questions reproduce the committed
     strict retention in results/extensions/longmemeval_stream_results.json at every K, exactly.
  2. Fit on train streams (label 1 = evidence turn of that stream's question):
       L1 logistic regression, C in {0.01, 0.1, 1, 10}, class_weight="balanced";
       L2 MLP (256 hidden, early stopping, seed 0), positives oversampled to balance;
       L3 hybrid: L1 logit (selected C) + lam * t / 100, lam in {0, 0.01, 0.03, 0.1, 0.3, 1}.
     Hyperparameters are chosen by validation strict retention at K = 50 (ties -> listed first).
  3. Kill test (P2) at K = 50 on validation: a rule passes if it closes >= 10% of the headroom
     over the best of B1-B4 and the paired bootstrap 95% lower bound of (rule - best) > 0.
OUTPUT
    results/learned/learned_retention_validation.json (mode "x")
"""
from __future__ import annotations

import functools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
import longmemeval_stream_study as L  # noqa: E402
import learned_retention as lr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "results" / "learned" / "longmemeval_split.json"
COMMITTED = ROOT / "results" / "extensions" / "longmemeval_stream_results.json"
OUT_VAL = ROOT / "results" / "learned" / "learned_retention_validation.json"
K_GRID = L.K_GRID
K_HEAD = 50
BASELINES = ["recency", "random", "frequency", "user_recency"]
C_GRID = [0.01, 0.1, 1.0, 10.0]
LAM_GRID = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
BOOT_SEED = 20261213
N_BOOT = 2000


def strict(buf, ev):
    return int(set(ev) <= {t.fact_id for t in buf})


def anyev(buf, ev):
    return int(bool(set(ev) & {t.fact_id for t in buf}))


def boot_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(N_BOOT, len(d)))
    s = d[idx].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]}


def boot_mean(a):
    a = np.asarray(a, float)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(a), size=(N_BOOT, len(a)))
    s = a[idx].mean(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def baseline_buffers(qs):
    """{rule: {K: [buffer per question]}} for B1-B3 (all 470, committed call order) and B4."""
    out = {}
    for rule in ("recency", "random", "frequency"):
        out[rule] = {}
        for K in K_GRID:
            rng = random.Random(L.SEED)  # as in longmemeval_stream_study.run_cell
            out[rule][K] = [L.retain_rule(rule, q["turns"], K, rng, q["evidence"]) for q in qs]
    out["user_recency"] = {K: [lr.user_recency(q["turns"], K) for q in qs] for K in K_GRID}
    return out


def sanity_reproduce(qs, bufs):
    committed = json.loads(COMMITTED.read_text())["grid"]
    worst = 0.0
    for rule in ("recency", "random", "frequency"):
        for K in K_GRID:
            got = float(np.mean([strict(b, q["evidence"]) for b, q in zip(bufs[rule][K], qs)]))
            want = committed[str(K)][rule]["oracle"]["retention"]
            worst = max(worst, abs(got - want))
            assert abs(got - want) < 1e-12, (rule, K, got, want)
    return worst


def train_matrix(train_qs, emb):
    xs, ys = [], []
    for q in train_qs:
        xs.append(lr.features(q["turns"], emb))
        y = np.zeros(len(q["turns"]), dtype=np.int8)
        y[q["evidence"]] = 1
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def evaluate(rule_fn, qs, emb_rng_free=True):
    """Per-question strict and any-evidence retention for a learned rule at every K."""
    res = {K: {"strict": [], "any": [], "bufs": []} for K in K_GRID}
    for q in qs:
        for K in K_GRID:
            buf = rule_fn(q["turns"], K)
            res[K]["strict"].append(strict(buf, q["evidence"]))
            res[K]["any"].append(anyev(buf, q["evidence"]))
            res[K]["bufs"].append(buf)
    return res


def cached_rule(score_fn):
    """Score each stream once; reuse across K."""
    cache = {}

    def rule(turns, K):
        key = id(turns)
        if key not in cache:
            cache[key] = list(score_fn(turns))
        return lr.topk_by_score(turns, cache[key], K)
    return rule


def dense_recall(bufs, qs):
    rng = random.Random(L.SEED)
    out = []
    for b, q in zip(bufs, qs):
        exp = study.select("dense", b, q["question"], L.K_RETRIEVAL, -1, rng)
        out.append(strict(exp, q["evidence"]))
    return out


def validation():
    if OUT_VAL.exists():
        raise SystemExit(f"refusing to overwrite {OUT_VAL}")
    t0 = time.time()
    qs = L.build(L.load())
    split = json.loads(SPLIT.read_text())
    by_id = {q["qid"]: q for q in qs}
    train_qs = [by_id[i] for i in split["train"]]
    val_ids = set(split["validation"])
    val_idx = [i for i, q in enumerate(qs) if q["qid"] in val_ids]
    val_qs = [qs[i] for i in val_idx]
    z = np.load(L.EMB_CACHE, allow_pickle=True)
    emb = dict(zip(z["texts"], z["vectors"]))
    study._EMB = emb
    study.tokenize = functools.lru_cache(maxsize=None)(study.tokenize)  # same function, memoized
    print(f"{len(qs)} questions; train {len(train_qs)}, validation {len(val_qs)}", flush=True)

    # 1. baselines and sanity
    bufs = baseline_buffers(qs)
    worst = sanity_reproduce(qs, bufs)
    print(f"sanity: B1-B3 reproduce committed retention (max abs dev {worst:.1e})", flush=True)
    base_val = {r: {K: [strict(bufs[r][K][i], qs[i]["evidence"]) for i in val_idx] for K in K_GRID}
                for r in BASELINES}

    # 2. fit
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    X, y = train_matrix(train_qs, emb)
    print(f"train turns {len(y)}, positives {int(y.sum())}", flush=True)

    candidates = {}
    logit_models = {}
    for C in C_GRID:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        m.fit(X, y)
        logit_models[C] = m
        rule = cached_rule(lambda turns, m=m: m.decision_function(lr.features(turns, emb)))
        candidates[f"L1_C{C}"] = evaluate(rule, val_qs)
        print(f"L1 C={C}: val strict@50 {np.mean(candidates[f'L1_C{C}'][K_HEAD]['strict']):.3f}", flush=True)
    best_C = max(C_GRID, key=lambda C: np.mean(candidates[f"L1_C{C}"][K_HEAD]["strict"]))  # max keeps first on ties

    for lam in LAM_GRID:
        m = logit_models[best_C]
        rule = cached_rule(lambda turns, m=m, lam=lam: m.decision_function(lr.features(turns, emb))
                           + lam * np.array([t.timestamp for t in turns], float) / 100.0)
        candidates[f"L3_lam{lam}"] = evaluate(rule, val_qs)
        print(f"L3 lam={lam}: val strict@50 {np.mean(candidates[f'L3_lam{lam}'][K_HEAD]['strict']):.3f}", flush=True)
    best_lam = max(LAM_GRID, key=lambda l: np.mean(candidates[f"L3_lam{l}"][K_HEAD]["strict"]))

    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    over = np.random.default_rng(0).choice(pos, size=len(neg), replace=True)
    idx = np.concatenate([neg, over])
    mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1,
                        random_state=0, max_iter=200)
    mlp.fit(X[idx], y[idx])
    rule = cached_rule(lambda turns: mlp.predict_proba(lr.features(turns, emb))[:, 1])
    candidates["L2_mlp"] = evaluate(rule, val_qs)
    print(f"L2 mlp: val strict@50 {np.mean(candidates['L2_mlp'][K_HEAD]['strict']):.3f} "
          f"(iters {mlp.n_iter_})", flush=True)

    selected = {"L1": f"L1_C{best_C}", "L2": "L2_mlp", "L3": f"L3_lam{best_lam}"}

    # 3. kill test and report
    out = {"design": "results/learned/prespec/L1_learned_retention.md", "phase": "validation",
           "n_validation": len(val_qs), "n_train_turns": int(len(y)), "n_train_positive": int(y.sum()),
           "sanity_max_abs_dev": worst, "selected": {"L1_C": best_C, "L3_lam": best_lam},
           "baselines": {}, "learned": {}, "grid_search": {}, "kill_test": {}}
    for r in BASELINES:
        out["baselines"][r] = {str(K): {"strict": float(np.mean(base_val[r][K])), "ci95": boot_mean(base_val[r][K])}
                               for K in K_GRID}
    for name, res in candidates.items():
        out["grid_search"][name] = float(np.mean(res[K_HEAD]["strict"]))
    for K in K_GRID:
        best_b = max(BASELINES, key=lambda r: np.mean(base_val[r][K]))  # first on ties
        bb = base_val[best_b][K]
        for lab, name in selected.items():
            res = candidates[name]
            s = res[K]["strict"]
            d = boot_diff(s, bb)
            denom = 1.0 - float(np.mean(bb))
            entry = out["learned"].setdefault(lab, {"config": name})
            entry[str(K)] = {"strict": float(np.mean(s)), "ci95": boot_mean(s), "any": float(np.mean(res[K]["any"])),
                             "best_baseline": best_b, "vs_best_baseline": d,
                             "headroom_closed": d["diff"] / denom if denom > 0 else None}
            if K == K_HEAD:
                entry[str(K)]["dense_recall_matched_access"] = float(np.mean(dense_recall(res[K]["bufs"], val_qs)))
                entry[str(K)]["by_type"] = {
                    t: float(np.mean([s[i] for i, q in enumerate(val_qs) if q["type"] == t]))
                    for t in sorted({q["type"] for q in val_qs})}
                passed = entry[str(K)]["headroom_closed"] >= 0.10 and d["ci95"][0] > 0
                out["kill_test"][lab] = {"headroom_closed": entry[str(K)]["headroom_closed"],
                                         "lower_bound": d["ci95"][0], "pass": bool(passed)}
    for r in BASELINES:
        out["baselines"][r][str(K_HEAD)]["dense_recall_matched_access"] = float(np.mean(
            dense_recall([bufs[r][K_HEAD][i] for i in val_idx], val_qs)))
    out["P1_user_recency_beats_recency_at_50"] = bool(np.mean(base_val["user_recency"][K_HEAD])
                                                     > np.mean(base_val["recency"][K_HEAD]))
    out["P2_kill_test_pass"] = any(v["pass"] for v in out["kill_test"].values())
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT_VAL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_VAL.open("x") as fh:
        json.dump(out, fh, indent=2)

    print("\nvalidation, strict retention at K=50")
    for r in BASELINES:
        print(f"  {r:<14}{out['baselines'][r]['50']['strict']*100:6.1f}")
    for lab, e in out["learned"].items():
        k = e["50"]
        print(f"  {lab} {e['config']:<12}{k['strict']*100:6.1f}  vs {k['best_baseline']}: "
              f"{k['vs_best_baseline']['diff']*100:+.1f} pp {[round(v*100,1) for v in k['vs_best_baseline']['ci95']]}"
              f"  headroom closed {k['headroom_closed']*100:.1f}%")
    print("P1:", out["P1_user_recency_beats_recency_at_50"], " P2 (kill test):", out["P2_kill_test_pass"])
    print(f"wrote {OUT_VAL} in {out['runtime_s']} s")


if __name__ == "__main__":
    {"validation": validation}[sys.argv[1]]()
