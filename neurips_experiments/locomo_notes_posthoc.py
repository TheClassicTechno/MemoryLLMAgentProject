"""POST HOC (not pre-registered): false-positive control of Study E split by LoCoMo category.

Motivation, noted after scoring: the notes memory N had a higher control rate (8.7%) than the other
bounded memories (2.0-4.2%), and the note prompt asks for absolute dates, so date answers may match
dates of other events. This splits own-conversation coverage and the (c+1) mod 10 control by category.
Output: results/extensions/locomo_notes_posthoc_control_by_category.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
from locomo_stream_study import build, session_keys, token_budget_recency, ntok, SFact  # noqa: E402
from locomo_provenance_validation import contains_answer  # noqa: E402
from locomo_summary_study import budgets, questions_with_answers, boot, rate  # noqa: E402
from locomo_notes_study import DATA, UPDATES, K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "extensions" / "locomo_notes_posthoc_control_by_category.json"

data = json.loads(DATA.read_text())
convs, _ = build(data)
B = budgets()
qa = questions_with_answers(data, convs)
upd = [json.loads(l) for l in UPDATES.read_text().splitlines()]
texts = {}
for c in convs:
    cid, x = c["cid"], data[c["cid"]]
    raw = study.retain("recency", c["turns"], K, random.Random(0))
    assert sum(ntok(t.content) for t in raw) == B[cid]
    summ = [SFact(i, x["session_summary"][f"{sk}_summary"], i, set()) for i, sk in enumerate(session_keys(x["conversation"]))]
    texts[("R", cid)] = "\n".join(t.content for t in raw)
    texts[("O", cid)] = "\n".join(o.content for o in token_budget_recency(c["obs"], B[cid]))
    texts[("L", cid)] = "\n".join(s.content for s in token_budget_recency(summ, B[cid]))
    texts[("N", cid)] = "\n".join([r for r in upd if r["cid"] == cid][-1]["notes"])
cids = [c["cid"] for c in convs]
out = {"post_hoc": True, "by_category": {}, "excluding_category_2": {}}
for label, mask in [(str(k), (lambda cat, k=k: cat == k)) for k in (1, 2, 3, 4)] + [("not_2", lambda cat: cat != 2)]:
    row = {}
    for kind in ("R", "O", "L", "N"):
        own = {cid: [int(contains_answer(texts[(kind, cid)], a)) for (_, a, cat) in qa[cid] if mask(cat)] for cid in cids}
        ctl = {cid: [int(contains_answer(texts[(kind, (cid + 1) % 10)], a)) for (_, a, cat) in qa[cid] if mask(cat)] for cid in cids}
        n_q = sum(len(v) for v in ctl.values())
        # categories with very few questions leave some resamples empty; no interval for them
        row[kind] = {"own": rate(own), "control": rate(ctl), "control_ci95": boot(ctl) if n_q >= 20 else None}
    row["n"] = sum(len(v) for v in own.values())
    (out["excluding_category_2"] if label == "not_2" else out["by_category"]).update(row if label == "not_2" else {label: row})
OUT.write_text(json.dumps(out, indent=2))
for label, row in list(out["by_category"].items()) + [("not 2", out["excluding_category_2"])]:
    print(f"cat {label:<5} n={row['n']:<4}", "  ".join(f"{k}: own {row[k]['own']*100:5.1f} ctl {row[k]['control']*100:5.1f}" for k in ("R", "O", "L", "N")))
