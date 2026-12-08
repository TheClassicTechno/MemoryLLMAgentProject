"""Study D: LoCoMo's released session summaries vs. raw turns at a matched word budget.

PREDICTIONS
    Pre-registered in neurips_experiments/PREDICTIONS_2026-12.md (Study D, D1-D5), committed before
    this script was run. Memories, metric, control and bootstrap reuse Study C's code
    (locomo_summary_study.py) unchanged; Study C's own summarizer (S) is not used.
USAGE
    python neurips_experiments/locomo_released_summary_study.py
OUTPUT
    results/extensions/locomo_released_summary_results.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
from locomo_stream_study import build, session_keys, token_budget_recency, ntok, SFact  # noqa: E402
from locomo_provenance_validation import contains_answer  # noqa: E402
from locomo_summary_study import DATA, K, N_BOOT, budgets, questions_with_answers, boot, rate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions" / "locomo_released_summary_results.json"
KINDS = ["R", "O", "L", "R_inf"]


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    data = json.loads(DATA.read_text())
    convs, _ = build(data)
    B = budgets()
    qa = questions_with_answers(data, convs)
    texts, n_items = {}, {}
    for c in convs:
        cid, x = c["cid"], data[c["cid"]]
        raw = study.retain("recency", c["turns"], K, random.Random(0))
        assert sum(ntok(t.content) for t in raw) == B[cid], "raw K=50 buffer must reproduce the committed budget"
        summ_items = [SFact(i, x["session_summary"][f"{sk}_summary"], i, set())
                      for i, sk in enumerate(session_keys(x["conversation"]))]
        obs = token_budget_recency(c["obs"], B[cid])
        summ = token_budget_recency(summ_items, B[cid])
        texts[("R", cid)] = "\n".join(t.content for t in raw)
        texts[("O", cid)] = "\n".join(o.content for o in obs)
        texts[("L", cid)] = "\n".join(s.content for s in summ)
        texts[("R_inf", cid)] = "\n".join(t.content for t in c["turns"])
        n_items[cid] = {"R": len(raw), "O": len(obs), "L": len(summ), "sessions": len(summ_items)}
        for k in ("O", "L"):
            assert sum(ntok(s) for s in texts[(k, cid)].split("\n")) <= B[cid], f"{k} exceeds budget"
    cids = [c["cid"] for c in convs]

    def cover(kind, src, mask=lambda cat: True):
        return {cid: [int(contains_answer(texts[(kind, src(cid))], a)) for (_, a, cat) in qa[cid] if mask(cat)]
                for cid in cids}

    def pd(a, b):
        d = {cid: [x - y for x, y in zip(a[cid], b[cid])] for cid in cids}
        return {"diff": rate(d), "ci95": boot(d)}

    own = lambda cid: cid
    other = lambda cid: (cid + 1) % 10
    out = {"config": {
        "k_raw_turns": K, "budget_words_per_conversation": B, "items_kept": n_items,
        "metric": "locomo_provenance_validation.contains_answer on the memory text",
        "control": "same memory type from conversation (c+1) mod 10",
        "n_questions": sum(len(v) for v in qa.values()), "n_boot": N_BOOT,
        "preregistration": "neurips_experiments/PREDICTIONS_2026-12.md (Study D)",
        "words_used": {k: {cid: len(texts[(k, cid)].split()) for cid in cids} for k in KINDS},
    }, "coverage": {}, "control": {}, "contrasts": {}, "by_category": {}, "excluding_category_2": {}}
    cov = {k: cover(k, own) for k in KINDS}
    for k in KINDS:
        out["coverage"][k] = {"rate": rate(cov[k]), "ci95": boot(cov[k])}
        ctl = cover(k, other)
        out["control"][k] = {"rate": rate(ctl), "ci95": boot(ctl)}
    for a, b in (("L", "R"), ("R_inf", "L"), ("L", "O"), ("O", "R")):
        out["contrasts"][f"{a}_minus_{b}"] = pd(cov[a], cov[b])
    no2 = lambda cat: cat != 2
    cov2 = {k: cover(k, own, no2) for k in KINDS}
    out["excluding_category_2"] = {"n": sum(len(v) for v in cov2["L"].values()),
                                   **{k: rate(cov2[k]) for k in KINDS},
                                   "L_minus_R": pd(cov2["L"], cov2["R"])}
    for cat in sorted({c for v in qa.values() for (_, _, c) in v}):
        cc = {k: cover(k, own, lambda x, cat=cat: x == cat) for k in KINDS}
        out["by_category"][str(cat)] = {"n": sum(len(v) for v in cc["L"].values()), **{k: rate(cc[k]) for k in KINDS}}
    pc = {k: {cid: rate({cid: cov[k][cid]}) for cid in cids} for k in KINDS}
    out["per_conversation"] = pc
    out["n_conversations_L_gt_R"] = sum(pc["L"][c] > pc["R"][c] for c in cids)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for k in KINDS:
        print(f"{k:<6} coverage {out['coverage'][k]['rate']*100:5.1f} {[round(v*100,1) for v in out['coverage'][k]['ci95']]}"
              f"   control {out['control'][k]['rate']*100:5.1f} {[round(v*100,1) for v in out['control'][k]['ci95']]}")
    for name, v in out["contrasts"].items():
        print(f"{name:<12} {v['diff']*100:+6.1f} pp {[round(x*100,1) for x in v['ci95']]}")
    e = out["excluding_category_2"]
    print("excl. cat 2: n", e["n"], {k: round(e[k] * 100, 1) for k in KINDS},
          "L-R", round(e["L_minus_R"]["diff"] * 100, 1), [round(x * 100, 1) for x in e["L_minus_R"]["ci95"]])
    print("by category:", {c: {k: (round(v * 100, 1) if k != "n" else v) for k, v in d.items()}
                           for c, d in out["by_category"].items()})
    print("conversations with L > R:", out["n_conversations_L_gt_R"], "/ 10")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
