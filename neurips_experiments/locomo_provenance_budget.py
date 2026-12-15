"""Matched-budget retention of LoCoMo observations under two matching rules (no model calls).

Re-scores Section 5.1's matched-token comparison with the judge-based rule from
locomo_provenance_validation.py: an observation buffer "retains" a question's
information if it contains an observation the blinded judge selected as stating
enough to answer, instead of an observation that cites the evidence turn.
Raw-turn retention is unchanged (an evidence turn is either in the buffer or not).
Unit of uncertainty: conversation (bootstrap over the 10).
Output: results/naacl/locomo_provenance_budget.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locomo_stream_study import K_GRID, SEED, build, ntok, token_budget_recency  # noqa: E402
from study import retain  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "locomo" / "locomo10.json"
RAW = ROOT / "results" / "naacl" / "locomo_provenance_raw.jsonl"
OUT = ROOT / "results" / "naacl" / "locomo_provenance_budget.json"
N_BOOT = 2000


def boot(per_conv, seed=9):
    keys = list(per_conv)
    pt = sum(sum(v) for v in per_conv.values()) / sum(len(v) for v in per_conv.values())
    rng = random.Random(seed)
    bs = sorted(sum(sum(per_conv[k]) for k in ks) / sum(len(per_conv[k]) for k in ks)
                for ks in ([keys[rng.randrange(len(keys))] for _ in keys] for _ in range(N_BOOT)))
    return {"rate": pt, "ci95": [bs[int(.025 * N_BOOT)], bs[int(.975 * N_BOOT) - 1]]}


def main():
    data = json.loads(DATA.read_text())
    convs, _ = build(data)
    judged = {}
    for l in RAW.read_text().splitlines():
        r = json.loads(l)
        if r.get("ok"):
            judged[(r["cid"], r["qi"])] = r
    # session-local observation texts, in the order shown to the judge
    sess_obs = []
    for x in data:
        by = {}
        for sk, spk in x["observation"].items():
            s = int(sk.split("_")[1])
            for _, its in spk.items():
                for text, _did in its:
                    by.setdefault(s, []).append(text)
        sess_obs.append(by)
    out = {"k_grid": K_GRID, "n_questions_judged": len(judged), "by_k": {}}
    for K in K_GRID:
        rng = random.Random(SEED)
        prov, judge, raw = {}, {}, {}
        n_items = {}
        for c in convs:
            raw_buf = retain("recency", c["turns"], K, rng)
            budget = sum(ntok(t.content) for t in raw_buf)
            obs_buf = token_budget_recency(c["obs"], budget)
            kept_texts = {o.content for o in obs_buf}
            raw_ids = {next(iter(t.cites)) for t in raw_buf}
            n_items[c["cid"]] = [len(raw_buf), len(obs_buf), budget]
            for qi, q in enumerate(c["qs"]):
                r = judged.get((c["cid"], qi))
                if r is None:
                    continue
                texts = sess_obs[c["cid"]].get(r["session"], [])
                sel = {texts[i - 1] for i in (r["parsed"].get("ids") or [])
                       if isinstance(i, int) and 1 <= i <= len(texts)}
                prov.setdefault(c["cid"], []).append(int(any(q["evidence"] in o.cites for o in obs_buf)))
                judge.setdefault(c["cid"], []).append(int(bool(sel & kept_texts)))
                raw.setdefault(c["cid"], []).append(int(q["evidence"] in raw_ids))
        out["by_k"][str(K)] = {
            "raw_turn_retention": boot(raw), "obs_retention_provenance": boot(prov),
            "obs_retention_judge": boot(judge),
            "mean_items_raw": sum(v[0] for v in n_items.values()) / len(n_items),
            "mean_items_obs": sum(v[1] for v in n_items.values()) / len(n_items),
            "mean_token_budget": sum(v[2] for v in n_items.values()) / len(n_items),
        }
        b = out["by_k"][str(K)]
        print(f"K={K:<4} tokens={b['mean_token_budget']:7.0f} items raw/obs={b['mean_items_raw']:.0f}/{b['mean_items_obs']:.0f}  "
              f"raw={b['raw_turn_retention']['rate']*100:5.1f}  obs(prov)={b['obs_retention_provenance']['rate']*100:5.1f}  "
              f"obs(judge)={b['obs_retention_judge']['rate']*100:5.1f} {[round(x*100,1) for x in b['obs_retention_judge']['ci95']]}")
    OUT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
