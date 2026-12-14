"""Learned query-blind retention: the single test run (LongMemEval test split + LoCoMo transfer).

Design and predictions: results/learned/prespec/L1_learned_retention.md. The rules are frozen by
results/learned/learned_retention_validation.json (selected C and lambda); this script refits them on
the same training data with the same settings and checks that the refit reproduces the validation
numbers exactly before it looks at any test question.

    python neurips_experiments/learned_retention_test.py check   # sanity only; no test outcome computed
    python neurips_experiments/learned_retention_test.py test    # the one test run (mode "x")

Sanity checks (stop on failure)
  - refit L1/L2/L3 reproduce validation strict retention at every K exactly;
  - LongMemEval B1-B3 reproduce the committed grid (inside learned_retention_study.sanity_reproduce);
  - LoCoMo B1-B3 reproduce results/naacl/locomo_stream_results.json grid.<K>.<rule>.oracle.retention.
LoCoMo transfer (fixed in the pre-spec)
  - primary: turns rendered "user: <text>" for the learned scorers; secondary: original "Speaker: text";
  - B4 (user-recency) equals recency under both renderings (all turns or no turns are "user");
  - headroom denominator: committed future-oracle retention minus the best baseline;
  - bootstrap over the 10 conversations (pooled mean, 2000 resamples), as future_oracle_study.py.
OUTPUT
    results/learned/learned_retention_test.json (mode "x")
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
import locomo_stream_study as LS  # noqa: E402
import learned_retention as lr  # noqa: E402
import learned_retention_study as S  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "results" / "learned" / "learned_retention_validation.json"
OUT = ROOT / "results" / "learned" / "learned_retention_test.json"
LOCOMO_COMMITTED = ROOT / "results" / "naacl" / "locomo_stream_results.json"
FUTURE_ORACLE = ROOT / "results" / "extensions" / "future_oracle_results.json"
N_BOOT = 2000


# ---------------------------------------------------------------- fitting (frozen settings)
def fit_rules(train_qs, emb, val):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    X, y = S.train_matrix(train_qs, emb)
    C, lam = val["selected"]["L1_C"], val["selected"]["L3_lam"]
    logit = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([neg, np.random.default_rng(0).choice(pos, size=len(neg), replace=True)])
    mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1,
                        random_state=0, max_iter=200).fit(X[idx], y[idx])

    def scorers(emb_map):
        return {
            "L1": lambda turns: logit.decision_function(lr.features(turns, emb_map)),
            "L2": lambda turns: mlp.predict_proba(lr.features(turns, emb_map))[:, 1],
            "L3": lambda turns: logit.decision_function(lr.features(turns, emb_map))
                                + lam * np.array([t.timestamp for t in turns], float) / 100.0,
        }
    return scorers


# ---------------------------------------------------------------- LongMemEval
def lme_eval(scorer, qs):
    rule = S.cached_rule(scorer)
    return S.evaluate(rule, qs)


def summarize_lme(res, base, qs, subset_mask):
    out = {}
    for K in S.K_GRID:
        s = [v for v, m in zip(res[K]["strict"], subset_mask) if m]
        best = max(S.BASELINES, key=lambda r: np.mean([v for v, m in zip(base[r][K], subset_mask) if m]))
        bb = [v for v, m in zip(base[best][K], subset_mask) if m]
        d = S.boot_diff(s, bb)
        denom = 1.0 - float(np.mean(bb))
        out[str(K)] = {"n": len(s), "strict": float(np.mean(s)), "ci95": S.boot_mean(s),
                       "any": float(np.mean([v for v, m in zip(res[K]["any"], subset_mask) if m])),
                       "best_baseline": best, "best_baseline_strict": float(np.mean(bb)),
                       "vs_best_baseline": d, "headroom_closed": d["diff"] / denom if denom > 0 else None}
    return out


# ---------------------------------------------------------------- LoCoMo
def locomo_setup():
    convs, _ = LS.build(json.loads(LS.DATA.read_text()))
    primary = []
    for c in convs:
        turns = [LS.SFact(t.fact_id, "user: " + t.content.split(": ", 1)[1], t.timestamp, t.cites)
                 for t in c["turns"]]
        primary.append(turns)
    return convs, primary


def locomo_embeddings(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(L.MODEL_NAME, device="mps")
    vecs = model.encode(sorted(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return {t: np.asarray(v, np.float32) for t, v in zip(sorted(texts), vecs)}


def locomo_baselines(convs):
    out = {}
    for rule in ("recency", "random", "frequency"):
        out[rule] = {}
        for K in LS.K_GRID:
            rng = random.Random(LS.SEED)  # as future_oracle_study.locomo
            out[rule][K] = [[LS.cites_any(buf, q["evidence"]) for q in c["qs"]]
                            for c in convs for buf in [study.retain(rule, c["turns"], K, rng)]]
    out["user_recency"] = {K: [[LS.cites_any(lr.user_recency(c["turns"], K), q["evidence"]) for q in c["qs"]]
                               for c in convs] for K in LS.K_GRID}
    return out


def locomo_sanity(base):
    committed = json.loads(LOCOMO_COMMITTED.read_text())["grid"]
    worst = 0.0
    for rule in ("recency", "random", "frequency"):
        for K in LS.K_GRID:
            g = base[rule][K]
            got = sum(map(sum, g)) / sum(map(len, g))
            want = committed[str(K)][rule]["oracle"]["retention"]
            worst = max(worst, abs(got - want))
            assert abs(got - want) < 1e-12, (rule, K, got, want)
    return worst


def pooled(groups):
    return sum(map(sum, groups)) / sum(map(len, groups))


def boot_groups(groups, seed=1):
    rng = np.random.default_rng(seed)
    sums = np.array([sum(g) for g in groups], float)
    cnts = np.array([len(g) for g in groups], float)
    idx = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    s = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def locomo_rule(scorer, turn_lists, convs, K):
    return [[LS.cites_any(lr.topk_by_score(turns, list(scorer(turns)), K), q["evidence"]) for q in c["qs"]]
            for turns, c in zip(turn_lists, convs)]


# ---------------------------------------------------------------- phases
def load_all():
    qs = L.build(L.load())
    split = json.loads(S.SPLIT.read_text())
    by_id = {q["qid"]: q for q in qs}
    z = np.load(L.EMB_CACHE, allow_pickle=True)
    emb = dict(zip(z["texts"], z["vectors"]))
    study._EMB = emb
    study.tokenize = functools.lru_cache(maxsize=None)(study.tokenize)
    return qs, split, by_id, emb


def sanity(qs, split, by_id, emb, val):
    """Refit reproduces validation exactly; baselines reproduce committed grids. No test outcome."""
    scorers = fit_rules([by_id[i] for i in split["train"]], emb, val)(emb)
    val_qs = [q for q in qs if q["qid"] in set(split["validation"])]  # same order as the validation run
    worst = 0.0
    for lab in ("L1", "L2", "L3"):
        res = lme_eval(scorers[lab], val_qs)
        for K in S.K_GRID:
            got, want = float(np.mean(res[K]["strict"])), val["learned"][lab][str(K)]["strict"]
            worst = max(worst, abs(got - want))
            assert abs(got - want) < 1e-12, (lab, K, got, want)
    bufs = S.baseline_buffers(qs)
    lme_dev = S.sanity_reproduce(qs, bufs)
    convs, _ = locomo_setup()
    lbase = locomo_baselines(convs)
    loc_dev = locomo_sanity(lbase)
    for K in LS.K_GRID:  # B4 equals recency on LoCoMo (no "user:" prefix in the original rendering)
        assert lbase["user_recency"][K] == lbase["recency"][K], K
    return scorers, bufs, convs, lbase, {"refit_vs_validation_max_abs_dev": worst,
                                         "lme_baselines_max_abs_dev": lme_dev,
                                         "locomo_baselines_max_abs_dev": loc_dev}


def check():
    val = json.loads(VAL.read_text())
    qs, split, by_id, emb = load_all()
    *_, dev = sanity(qs, split, by_id, emb, val)
    print("sanity passed:", dev)


def test():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    t0 = time.time()
    val = json.loads(VAL.read_text())
    qs, split, by_id, emb = load_all()
    scorers, bufs, convs, lbase, dev = sanity(qs, split, by_id, emb, val)
    print("sanity passed:", dev, flush=True)

    test_ids = set(split["test"])
    t_idx = [i for i, q in enumerate(qs) if q["qid"] in test_ids]
    t_qs = [qs[i] for i in t_idx]
    base = {r: {K: [S.strict(bufs[r][K][i], qs[i]["evidence"]) for i in t_idx] for K in S.K_GRID}
            for r in S.BASELINES}
    masks = {"test_all": [True] * len(t_qs),
             "test_clean": [q["qid"] in set(split["test_clean"]) for q in t_qs],
             "test_strict": [q["qid"] in set(split["test_strict"]) for q in t_qs]}
    out = {"design": "results/learned/prespec/L1_learned_retention.md", "phase": "test",
           "frozen_from": "results/learned/learned_retention_validation.json",
           "selected": val["selected"], "sanity": dev, "longmemeval": {}, "locomo": {}}
    lme = {}
    for lab in ("L1", "L2", "L3"):
        lme[lab] = lme_eval(scorers[lab], t_qs)
        out["longmemeval"][lab] = {sub: summarize_lme(lme[lab], base, t_qs, m) for sub, m in masks.items()}
        res50 = lme[lab][S.K_HEAD]
        out["longmemeval"][lab]["dense_recall_matched_access_50"] = float(np.mean(S.dense_recall(res50["bufs"], t_qs)))
        out["longmemeval"][lab]["by_type_50"] = {
            t: float(np.mean([s for s, q in zip(res50["strict"], t_qs) if q["type"] == t]))
            for t in sorted({q["type"] for q in t_qs})}
    out["longmemeval"]["baselines"] = {r: {sub: {str(K): float(np.mean([v for v, m in zip(base[r][K], mk) if m]))
                                                 for K in S.K_GRID} for sub, mk in masks.items()}
                                       for r in S.BASELINES}
    out["longmemeval"]["baselines_dense_recall_50"] = {
        r: float(np.mean(S.dense_recall([bufs[r][S.K_HEAD][i] for i in t_idx], t_qs))) for r in S.BASELINES}

    # LoCoMo transfer
    _, primary = locomo_setup()
    texts = {t.content for ts in primary for t in ts} | {t.content for c in convs for t in c["turns"]}
    loc_emb = locomo_embeddings(texts)
    fo = json.loads(FUTURE_ORACLE.read_text())["locomo"]
    renderings = {"primary_user_prefix": primary, "secondary_speaker_prefix": [c["turns"] for c in convs]}
    loc_scorers = fit_rules([by_id[i] for i in split["train"]], emb, val)(loc_emb)
    for rname, turn_lists in renderings.items():
        out["locomo"][rname] = {}
        for lab in ("L1", "L2", "L3"):
            out["locomo"][rname][lab] = {}
            for K in LS.K_GRID:
                g = locomo_rule(loc_scorers[lab], turn_lists, convs, K)
                best = max(("recency", "random", "frequency", "user_recency"), key=lambda r: pooled(lbase[r][K]))
                diff = [[a - b for a, b in zip(x, y)] for x, y in zip(g, lbase[best][K])]
                fo_ret = fo[str(K)]["future_oracle"]["retention"]
                denom = fo_ret - pooled(lbase[best][K])
                out["locomo"][rname][lab][str(K)] = {
                    "retention": pooled(g), "ci95": boot_groups(g), "best_baseline": best,
                    "best_baseline_retention": pooled(lbase[best][K]), "future_oracle_retention": fo_ret,
                    "vs_best_baseline": {"diff": pooled(diff), "ci95": boot_groups(diff)},
                    "headroom_closed": pooled(diff) / denom if denom > 0 else None}
    out["locomo"]["baselines"] = {r: {str(K): pooled(lbase[r][K]) for K in LS.K_GRID} for r in lbase}

    # predictions
    l1 = out["longmemeval"]["L1"]["test_clean"]["50"]
    sel = max(("L1", "L2", "L3"), key=lambda l: val["learned"][l]["50"]["strict"])  # validation choice
    selc = out["longmemeval"][sel]["test_clean"]["50"]
    locp = out["locomo"]["primary_user_prefix"][sel]["50"]
    out["selected_rule_by_validation"] = sel
    out["P3_test_clean_headroom_closed_ge_20pct"] = bool(selc["headroom_closed"] >= 0.20)
    out["P4_locomo_weaker_but_beats_best_baseline"] = bool(
        locp["headroom_closed"] < selc["headroom_closed"] and locp["vs_best_baseline"]["diff"] > 0)
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in ("selected_rule_by_validation", "P3_test_clean_headroom_closed_ge_20pct",
                                          "P4_locomo_weaker_but_beats_best_baseline")}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    {"check": check, "test": test}[sys.argv[1]]()
