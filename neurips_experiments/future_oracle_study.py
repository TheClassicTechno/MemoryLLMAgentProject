"""Future-oracle (Belady-style) retention: how much headroom do query-blind rules leave? (Task 5)

PREDICTIONS
    Pre-registered in neurips_experiments/PREDICTIONS_2026-12.md (Study B, B1-B3), committed
    before this script was written.

DESIGN
    future_oracle (retention_ext.py) is PRIVILEGED: it sees the required items of every query
    asked of the stream and keeps the K items that complete the most queries. With all queries
    after the stream, this is Belady's optimal offline policy restated as a choice of final set.
    For single-item queries (all datasets here), the greedy choice is exactly optimal
    (tests/test_retention_ext.py checks this against brute force).
    Its retention rate is compared with the online, query-blind rules on the same streams:
      - synthetic: 300 episodes (study.py, seed 20260829), 2 queries each, K in {2,3,5,10,20};
      - SQuAD:     300 episodes (squad_stream_study.build_episodes, seed 20260829), 1 query, K=5;
      - LoCoMo:    10 conversations (locomo_stream_study.build), 1,122 single-evidence questions
                   sharing one buffer per conversation, K in {25,50,100,200}.
    Online rules are called exactly as in the original studies, with the same seeds, so their
    retention rates must match the committed results (asserted for LoCoMo).
    Retention rate only. Selection is not involved: an oracle selector reaches the retention
    rate whenever k >= the items a query needs.
    Bootstrap: over episodes (synthetic), questions (SQuAD), conversations (LoCoMo); 2000 resamples.
OUTPUT
    results/extensions/future_oracle_results.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
import retention_ext as rx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions" / "future_oracle_results.json"
N_BOOT = 2000
ONLINE = ["recency", "random", "frequency"]


def boot(groups, seed=1):
    """groups: list of per-unit lists of 0/1 (or diffs); pooled mean CI over resampled units."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    sums = np.array([sum(g) for g in groups], float)
    cnts = np.array([len(g) for g in groups], float)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    s = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def summarize(per_rule):
    """per_rule: rule -> list of per-unit lists of retained flags."""
    res = {r: {"retention": sum(map(sum, g)) / sum(map(len, g)), "ci95": boot(g)} for r, g in per_rule.items()}
    best = max(ONLINE, key=lambda r: res[r]["retention"])
    diff = [[a - b for a, b in zip(fo, bo)] for fo, bo in zip(per_rule["future_oracle"], per_rule[best])]
    res["headroom_vs_best_online"] = {"best_online": best,
                                      "diff": sum(map(sum, diff)) / sum(map(len, diff)), "ci95": boot(diff)}
    return res


def synthetic():
    eps = study.generate_episode_set(study.N_EPISODES, study.SEED, distractor_density=study.DISTRACTOR_DENSITY)
    out = {}
    for K in (2, 3, 5, 10, 20):
        per = {}
        for rule in ONLINE + ["future_oracle"]:
            rng = random.Random(study.SEED)
            groups = []
            for ep in eps:
                needed = [{q.required_fact_id} for q in ep.questions]
                buf = (rx.future_oracle(ep.facts, K, needed) if rule == "future_oracle"
                       else study.retain(rule, ep.facts, K, rng))
                kept = {f.fact_id for f in buf}
                groups.append([int(n <= kept) for n in needed])
            per[rule] = groups
        out[str(K)] = summarize(per)
    return out


def squad():
    import squad_stream_study as sq
    eps = sq.build_episodes(random.Random(sq.SEED))
    per = {}
    for rule in ONLINE + ["future_oracle"]:
        rng = random.Random(sq.SEED)
        groups = []
        for ep in eps:
            need = {ep["required_fact_id"]}
            buf = (rx.future_oracle(ep["facts"], sq.K_MEMORY, [need]) if rule == "future_oracle"
                   else study.retain(rule, ep["facts"], sq.K_MEMORY, rng))
            groups.append([int(need <= {f.fact_id for f in buf})])
        per[rule] = groups
    return {str(sq.K_MEMORY): summarize(per)}


def locomo():
    import locomo_stream_study as ls
    convs, _ = ls.build(json.loads(ls.DATA.read_text()))
    committed = json.loads((ROOT / "results" / "naacl" / "locomo_stream_results.json").read_text())["grid"]
    out = {"distinct_evidence_turns_per_conversation": [len({q["evidence"] for q in c["qs"]}) for c in convs],
           "questions_per_conversation": [len(c["qs"]) for c in convs]}
    for K in ls.K_GRID:
        per = {}
        for rule in ONLINE + ["future_oracle"]:
            rng = random.Random(ls.SEED)
            groups = []
            for c in convs:
                if rule == "future_oracle":
                    by_dia = {next(iter(t.cites)): t.fact_id for t in c["turns"]}
                    buf = rx.future_oracle(c["turns"], K, [{by_dia[q["evidence"]]} for q in c["qs"]])
                else:
                    buf = study.retain(rule, c["turns"], K, rng)
                groups.append([ls.cites_any(buf, q["evidence"]) for q in c["qs"]])
            per[rule] = groups
        res = summarize(per)
        for rule in ONLINE:  # online rules must reproduce the committed LoCoMo grid exactly
            assert abs(res[rule]["retention"] - committed[str(K)][rule]["oracle"]["retention"]) < 1e-12, (K, rule)
        out[str(K)] = res
    return out


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    out = {"config": {"rule": "future_oracle (PRIVILEGED; retention_ext.py)", "online_rules": ONLINE,
                      "n_boot": N_BOOT, "preregistration": "neurips_experiments/PREDICTIONS_2026-12.md (Study B)",
                      "note": "LongMemEval future-oracle rows are in longmemeval_stream_results.json"},
           "synthetic": synthetic(), "squad": squad(), "locomo": locomo()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for ds in ("synthetic", "squad", "locomo"):
        for K, r in out[ds].items():
            if not isinstance(r, dict) or "future_oracle" not in r:
                continue
            h = r["headroom_vs_best_online"]
            print(f"{ds:<10}K={K:<4} future_oracle {r['future_oracle']['retention']*100:5.1f}  "
                  + "  ".join(f"{x} {r[x]['retention']*100:5.1f}" for x in ONLINE)
                  + f"  | headroom {h['diff']*100:+.1f} pp {[round(v*100,1) for v in h['ci95']]} vs {h['best_online']}")
    print("LoCoMo distinct evidence turns/conv:", out["locomo"]["distinct_evidence_turns_per_conversation"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
