"""Conversation-clustered sensitivity for the LoCoMo retention audit (NAACL round 5).
Resamples the 10 conversations with replacement (5000 draws, seed 20261012), keeps every audited
question of each drawn conversation, and recomputes the stratum-weighted coverage. No model calls.
Output: results/naacl/locomo_judge_audit_cluster.json"""
import json, random
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results" / "naacl"
key = json.load(open(R / "judge_audit" / "key.json")); ann = json.load(open(R / "judge_audit" / "annotations.json"))
pop = key["population"]; N = sum(pop.values())
items = [(k["stratum"], k["cid"], ann[p]["answerable"], bool(ann[p]["answerable"]) or bool(ann[p].get("partial")))
         for p, k in key["items"].items()]
def est(its, idx):
    by = {}
    for s, c, a, l in its: by.setdefault(s, []).append((a, l)[idx])
    return sum(pop[s] / N * sum(v) / len(v) for s, v in by.items())
convs = sorted({c for _, c, _, _ in items}); rng = random.Random(20261012); out = {}
for idx, name in ((0, "strict"), (1, "lenient")):
    bs = []
    for _ in range(5000):
        draw = [convs[rng.randrange(len(convs))] for _ in convs]
        its = [it for c in draw for it in items if it[1] == c]
        if len({s for s, _, _, _ in its}) < 4: continue
        bs.append(est(its, idx))
    bs.sort(); out[name] = {"point": est(items, idx), "ci95_conv_cluster": [bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]], "n_boot_used": len(bs)}
out["items_per_conversation"] = dict(Counter(c for _, c, _, _ in items))
json.dump(out, open(R / "locomo_judge_audit_cluster.json", "w"), indent=2); print(json.dumps(out, indent=1))
