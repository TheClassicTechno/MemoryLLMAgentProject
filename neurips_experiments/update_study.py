"""Study G (PREDICTIONS_2026-12.md): updated facts under matched access.

G1  Evidence intervention: 200 questions, four 3-line contexts (A current only, B stale only,
    C both, D neither); same reader, question and context size.
G2  Decomposition on update questions: 300 episodes x 2 questions, stream of 12 facts (10 + one
    update per question slot). Cells (k=3): keep_all+dense, recency(K=5)+dense,
    recency(K=5)+recency. The reader answers from the exposed facts.
G2-ordinary  The same cells on the same 300 episodes WITHOUT the inserted updates (stream of 10).
    This is how P3 ("smaller than on ordinary questions") is evaluated; fixed 2026-12-17 before
    any run, together with the abstention list below.

Every context line is "[turn t] The <slot> is <value>." in arrival order (t = 1-based position).
Answers are scored with RQ4's normalize(): current (new value), stale (old value), abstain (any
ABSTAIN phrase below), other. Bootstrap: 2,000 resamples over episodes, seed 20261217.

    python neurips_experiments/update_study.py --smoke   # 3 episodes, prints, writes nothing
    python neurips_experiments/update_study.py           # full run, writes results/naacl/update_study*
"""
from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S  # noqa: E402
from llm_answer_study import PROMPT, normalize  # noqa: E402

SEED = 20261217
READER = "qwen3.5:9b"
SYSTEM = "Reply with only the answer: a single word or short phrase, no explanation."  # RQ4's
OLLAMA = "http://localhost:11434/api/chat"
N_G1_EPISODES, N_G2_EPISODES, K_MEM, K_SEL, N_BOOT = 100, 300, 5, 3, 2000
ABSTAIN = ("no information", "not mentioned", "not provided", "not specified", "not stated",
           "not available", "unknown", "cannot", "can t", "don t know", "not given", "none",
           "no answer", "not in the context", "insufficient")
CELLS = (("keep_all", "dense"), ("recency", "dense"), ("recency", "recency"))
OUT = Path(__file__).resolve().parent.parent / "results" / "naacl" / "update_study.json"
OUT_REC = OUT.with_name("update_study_records.jsonl")


def ask(prompt: str) -> str:
    body = json.dumps({"model": READER, "stream": False, "think": False,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": prompt}],
                       "options": {"temperature": 0, "seed": 0, "num_predict": 32}}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.loads(r.read())["message"]["content"]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def outcome(pred: str, new: str, old: str) -> str:
    p = normalize(pred)
    if p == normalize(new):
        return "current"
    if p == normalize(old):
        return "stale"
    if not p or any(a in p for a in ABSTAIN):
        return "abstain"
    return "other"


def with_updates(ep: S.Episode, rng: random.Random):
    """Insert one update per question slot after its original; renumber positions."""
    facts = list(ep.facts)
    pairs = []
    for j, q in enumerate(ep.questions):
        old = next(f for f in facts if f.fact_id == q.required_fact_id)
        new_val = rng.choice([v for v in S.VALUE_POOLS[old.fact_type] if v != old.value])
        new = S.Fact(fact_id=100 + j, slot=old.slot, value=new_val, fact_type=old.fact_type,
                     timestamp=-1)
        pos = rng.randint(facts.index(old) + 1, len(facts))
        facts.insert(pos, new)
        pairs.append((q, old, new))
    for t, f in enumerate(facts):
        f.timestamp = t
    return facts, pairs


def context(facts) -> str:
    lines = [f"[turn {f.timestamp + 1}] {f.content}" for f in sorted(facts, key=lambda f: f.timestamp)]
    return "\n".join(lines) if lines else "(no information available)"


def fresh(ep_id: int, rng: random.Random) -> S.Episode:
    return S.generate_episode(ep_id, rng, num_facts=10, num_questions=2,
                              distractor_density=S.DISTRACTOR_DENSITY)


def boot(vals_by_ep: list[list[float]]):
    ep_means = [np.mean(v) for v in vals_by_ep]
    idx = np.random.default_rng(SEED).integers(0, len(ep_means), size=(N_BOOT, len(ep_means)))
    flat = [np.array(v, float) for v in vals_by_ep]
    stats = [np.concatenate([flat[i] for i in row]).mean() for row in idx]
    return float(np.concatenate(flat).mean()), [float(np.percentile(stats, 2.5)),
                                                float(np.percentile(stats, 97.5))]


def run(n_g1: int, n_g2: int, write: bool):
    rng = random.Random(SEED)
    records = []
    # ---------------- G1
    for e in range(n_g1):
        ep = fresh(e, rng)
        facts, pairs = with_updates(ep, rng)
        for q, old, new in pairs:
            others = [f for f in facts if f.slot != old.slot]
            fill = rng.sample(others, 3)
            ctxs = {"A_current": [new] + fill[:2], "B_stale": [old] + fill[:2],
                    "C_both": [old, new] + fill[:1], "D_neither": fill[:3]}
            for c, fs in ctxs.items():
                pred = ask(PROMPT.format(context=context(fs), question=q.text(informative=True)))
                records.append({"part": "G1", "episode": e, "question": q.question_id, "condition": c,
                                "new": new.value, "old": old.value, "prediction": pred,
                                "outcome": outcome(pred, new.value, old.value)})
    # ---------------- G2 and G2-ordinary (same episodes)
    for e in range(n_g2):
        ep = fresh(1000 + e, rng)
        base = [S.Fact(f.fact_id, f.slot, f.value, f.fact_type, f.timestamp) for f in ep.facts]
        upd, pairs = with_updates(ep, rng)
        for part, facts in (("G2", upd), ("G2_ordinary", base)):
            for q, old, new in pairs:
                target = new if part == "G2" else next(f for f in facts if f.fact_id == old.fact_id)
                stale = old if part == "G2" else None
                for ret, sel in CELLS:
                    buf = list(facts) if ret == "keep_all" else S.retain("recency", facts, K_MEM, rng)
                    qt = q.text(informative=True)
                    exp = S.select(sel, buf, qt, K_SEL, target.fact_id, rng)
                    ids = {f.fact_id for f in exp}
                    has_new = target.fact_id in ids
                    has_old = stale is not None and stale.fact_id in ids
                    state = {(1, 0): "current_only", (0, 1): "stale_only", (1, 1): "both",
                             (0, 0): "neither"}[(int(has_new), int(has_old))]
                    pred = ask(PROMPT.format(context=context(exp), question=qt))
                    records.append({"part": part, "episode": e, "question": q.question_id,
                                    "cell": f"{ret}+{sel}", "state": state, "new": target.value,
                                    "old": stale.value if stale else None, "prediction": pred,
                                    "outcome": outcome(pred, target.value, stale.value if stale else
                                                       "\x00never")})
        if not write:
            print(e, [(r["cell"], r["state"], r["prediction"], r["outcome"]) for r in records[-6:]])
    return records


def summarize(records):
    out = {"design": "neurips_experiments/PREDICTIONS_2026-12.md, Study G", "reader": READER,
           "seed": SEED, "n_boot": N_BOOT, "abstain_phrases": ABSTAIN, "G1": {}, "G2": {},
           "G2_ordinary": {}}
    g1 = [r for r in records if r["part"] == "G1"]
    for c in ("A_current", "B_stale", "C_both", "D_neither"):
        rs = [r for r in g1 if r["condition"] == c]
        out["G1"][c] = {"n": len(rs), **{o: sum(r["outcome"] == o for r in rs) / len(rs)
                                        for o in ("current", "stale", "abstain", "other")}}
    for part in ("G2", "G2_ordinary"):
        rs = [r for r in records if r["part"] == part]
        eps = sorted({r["episode"] for r in rs})
        per = {}
        for ret, sel in CELLS:
            cell = f"{ret}+{sel}"
            cr = [r for r in rs if r["cell"] == cell]
            per[cell] = {e: [float(r["outcome"] == "current") for r in cr if r["episode"] == e] for e in eps}
            out[part][cell] = {"n": len(cr), "current_accuracy": boot(list(per[cell].values())),
                               **{f"state_{s}": sum(r["state"] == s for r in cr) / len(cr)
                                  for s in ("current_only", "stale_only", "both", "neither")},
                               **{f"outcome_{o}": sum(r["outcome"] == o for r in cr) / len(cr)
                                  for o in ("current", "stale", "abstain", "other")}}

        def diff(a, b):
            return boot([[x - y for x, y in zip(per[a][e], per[b][e])] for e in eps])
        out[part]["mixed"] = diff("keep_all+dense", "recency+recency")
        out[part]["access"] = diff("keep_all+dense", "recency+dense")
        out[part]["query_awareness"] = diff("recency+dense", "recency+recency")
    g2 = out["G2"]
    out["P1"] = {"A_current_ge_90": out["G1"]["A_current"]["current"] >= 0.90,
                 "B_stale_ge_80": out["G1"]["B_stale"]["stale"] >= 0.80,
                 "C_current_lt_A": out["G1"]["C_both"]["current"] < out["G1"]["A_current"]["current"],
                 "D_mostly_abstain_or_other": out["G1"]["D_neither"]["abstain"]
                 + out["G1"]["D_neither"]["other"] > 0.5}
    out["P2_both_keepall_gt_recency"] = g2["keep_all+dense"]["state_both"] > g2["recency+dense"]["state_both"]
    out["P3_access_update_lt_ordinary"] = g2["access"][0] < out["G2_ordinary"]["access"][0]
    return out


def main():
    smoke = "--smoke" in sys.argv
    if not smoke:
        for p in (OUT, OUT_REC):
            if p.exists():
                raise SystemExit(f"refusing to overwrite {p}")
    t0 = time.time()
    recs = run(2 if smoke else N_G1_EPISODES, 3 if smoke else N_G2_EPISODES, write=not smoke)
    res = summarize(recs)
    res["runtime_s"] = round(time.time() - t0, 1)
    if smoke:
        print(json.dumps(res["G1"], indent=1)); print(f"{len(recs)} records, {res['runtime_s']} s")
        return
    with OUT_REC.open("x") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    with OUT.open("x") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("P")}, indent=1))
    print(f"wrote {OUT} ({len(recs)} records, {res['runtime_s']} s)")


if __name__ == "__main__":
    main()
