"""Blinded audit of the LoCoMo semantic-retention judge (NAACL round 3; plan E7a/E7b).

QUESTION
    Does the gemini-2.5-flash-lite judge's "answer conveyed by the session's
    observations" label agree with independent labels, especially where it
    disagrees with the citation (provenance) rule?

DESIGN
    Strata over the 1,121 judged questions: provenance (an observation cites the
    evidence turn) x judge (some observation selected). 20 questions per
    stratum, sampled with a fixed seed. The annotator sees the question, the gold
    answer and the numbered session observations (the judge's exact input), in
    shuffled order, under the judge's own rubric. It does not see the stratum,
    the judge's ids, or which observation cites the evidence turn.
    Annotator: Claude Opus 5.5 (a model, not a human; it knew the hypotheses).
    A blank sheet with the same items is exported for a human audit.

PREDICTION (before annotation)
    Judge agreement >= 80% in the two agreement strata; in the two disagreement
    strata the annotator sides with the judge in >= 50%; stratum-weighted
    coverage within +-8 pp of 74.3%.
KILL
    Weighted judge agreement < 70%: the 74.3% figure is not supported.

USAGE
    python locomo_judge_audit.py make    -> audit/packet.md, audit/key.json, audit/human_sheet.csv
    python locomo_judge_audit.py score   -> results/naacl/locomo_judge_audit.json
                                            (reads audit/annotations.json)
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locomo_provenance_validation import RAW, items  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AUD = ROOT / "results" / "naacl" / "judge_audit"
OUT = ROOT / "results" / "naacl" / "locomo_judge_audit.json"
SEED = 20261012
PER_STRATUM = 20
N_BOOT = 5000


def valid_ids(r):
    """Judge ids filtered exactly as in locomo_provenance_validation.main."""
    return [i for i in ((r.get("parsed") or {}).get("ids") or [])
            if isinstance(i, int) and 1 <= i <= r["n_session_obs"]]


def stratum(r):
    cited = bool(r["citing_ids"])
    judged = bool(valid_ids(r))
    return f"{'cited' if cited else 'uncited'}_{'judge_yes' if judged else 'judge_no'}"


def load_rows():
    raw = [json.loads(l) for l in RAW.read_text().splitlines()]
    prompts = {(w["cid"], w["qi"]): w["prompt"] for w in items()}
    return [dict(r, prompt=prompts[(r["cid"], r["qi"])]) for r in raw]


def make():
    AUD.mkdir(parents=True, exist_ok=True)
    if (AUD / "key.json").exists():
        raise SystemExit("audit already built; refusing to overwrite")
    rows = load_rows()
    ok = [r for r in rows if r.get("ok")]
    by = {}
    for r in ok:
        by.setdefault(stratum(r), []).append(r)
    rng = random.Random(SEED)
    sample = []
    for s in sorted(by):
        sample += [(s, r) for r in rng.sample(by[s], min(PER_STRATUM, len(by[s])))]
    rng.shuffle(sample)
    key, md, sheet = {}, ["# LoCoMo retention audit packet\n",
                          "For each item: do the NOTES, on their own or together, state enough to arrive at the GOLD "
                          "ANSWER? Paraphrases count; no outside knowledge; a relative time without its anchoring "
                          "date does not count for a date answer. Record answerable (yes/no) and the note numbers.\n"], []
    for i, (s, r) in enumerate(sample, 1):
        pid = f"M{i:03d}"
        key[pid] = {"cid": r["cid"], "qi": r["qi"], "stratum": s,
                    "judge_ids": valid_ids(r), "citing_ids": r["citing_ids"]}
        body = r["prompt"].split("NOTES (extracted from one conversation session):\n", 1)[1].split("\n\nWhich notes", 1)[0]
        md.append(f"\n## {pid}\nQUESTION: {r['question']}\nGOLD ANSWER: {r['answer']}\nNOTES:\n{body}\n")
        sheet.append({"item": pid, "question": r["question"], "gold_answer": r["answer"], "notes": body,
                      "answerable_yes_no": "", "note_ids": "", "annotator_initials": ""})
    (AUD / "packet.md").write_text("".join(md))
    (AUD / "key.json").write_text(json.dumps({"seed": SEED, "per_stratum": PER_STRATUM,
                                              "population": {s: len(v) for s, v in by.items()},
                                              "items": key}, indent=1))
    with (AUD / "human_sheet.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    print(f"wrote {len(sample)} items; population {({s: len(v) for s, v in by.items()})}")


def score():
    key = json.loads((AUD / "key.json").read_text())
    ann = json.loads((AUD / "annotations.json").read_text())
    pop = key["population"]
    N = sum(pop.values())
    per = {}
    for pid, k in key["items"].items():
        a = ann[pid]
        per.setdefault(k["stratum"], []).append({
            "pid": pid, "annot": bool(a["answerable"]), "judge": bool(k["judge_ids"]),
            "annot_lenient": bool(a["answerable"]) or bool(a.get("partial")),
            "cited": bool(k["citing_ids"]),
            "annot_ids_overlap_citing": bool(set(a.get("ids", [])) & set(k["citing_ids"])),
        })
    strata = {}
    for s, xs in sorted(per.items()):
        n = len(xs)
        strata[s] = {"n_audited": n, "population": pop[s],
                     "annotator_answerable_rate": sum(x["annot"] for x in xs) / n,
                     "judge_agreement": sum(x["annot"] == x["judge"] for x in xs) / n,
                     "citation_agreement": sum(x["annot"] == x["cited"] for x in xs) / n}

    def weighted(fn, groups):
        return sum(pop[s] / N * fn(groups[s]) for s in groups)

    f_cov = lambda xs: sum(x["annot"] for x in xs) / len(xs)
    f_jag = lambda xs: sum(x["annot"] == x["judge"] for x in xs) / len(xs)
    f_cag = lambda xs: sum(x["annot"] == x["cited"] for x in xs) / len(xs)
    rng = random.Random(SEED)
    boots = {"coverage": [], "judge_agreement": [], "citation_agreement": []}
    for _ in range(N_BOOT):
        g = {s: [xs[rng.randrange(len(xs))] for _ in xs] for s, xs in per.items()}
        boots["coverage"].append(weighted(f_cov, g))
        boots["judge_agreement"].append(weighted(f_jag, g))
        boots["citation_agreement"].append(weighted(f_cag, g))

    def ci(v):
        v = sorted(v)
        return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]

    f_cov_l = lambda xs: sum(x["annot_lenient"] for x in xs) / len(xs)
    f_jag_l = lambda xs: sum(x["annot_lenient"] == x["judge"] for x in xs) / len(xs)
    f_cag_l = lambda xs: sum(x["annot_lenient"] == x["cited"] for x in xs) / len(xs)
    sensitivity = {"partial_counted_answerable": {
        "coverage_annotator": weighted(f_cov_l, per), "judge_agreement": weighted(f_jag_l, per),
        "citation_agreement": weighted(f_cag_l, per),
        "per_stratum_judge_agreement": {s: f_jag_l(xs) for s, xs in per.items()}}}

    # judge precision / recall against annotator, population-weighted
    def wsum(pred):
        return sum(pop[s] / N * sum(pred(x) for x in xs) / len(xs) for s, xs in per.items())
    tp = wsum(lambda x: x["judge"] and x["annot"])
    fp = wsum(lambda x: x["judge"] and not x["annot"])
    fn = wsum(lambda x: (not x["judge"]) and x["annot"])
    ctp = wsum(lambda x: x["cited"] and x["annot"])
    cfp = wsum(lambda x: x["cited"] and not x["annot"])
    cfn = wsum(lambda x: (not x["cited"]) and x["annot"])

    # E7a: the one malformed judge response
    raw = [json.loads(l) for l in RAW.read_text().splitlines()]
    yes = sum(bool(valid_ids(r)) for r in raw if r.get("ok"))
    n_ok = sum(1 for r in raw if r.get("ok"))
    failed = [{"cid": r["cid"], "qi": r["qi"], "error": r.get("error"), "cited": bool(r["citing_ids"]),
               "string_citing": r.get("string_citing")} for r in raw if not r.get("ok")]
    # POST HOC (added after scoring): split by temporal (LoCoMo category 2) vs. other questions
    from locomo_stream_study import DATA, build
    convs, _ = build(json.loads(DATA.read_text()))
    cat = {(c["cid"], i): q["category"] for c in convs for i, q in enumerate(c["qs"])}
    popcat = {}
    for r in raw:
        if r.get("ok"):
            k2 = (stratum(r), cat[(r["cid"], r["qi"])] == 2)
            popcat[k2] = popcat.get(k2, 0) + 1
    by_temporal = {}
    for temporal in (True, False):
        num = agree = jy = 0.0
        tot = sum(v for (st_, t), v in popcat.items() if t == temporal)
        n_aud = 0
        for s_ in pop:
            its = [(pid, k) for pid, k in key["items"].items()
                   if k["stratum"] == s_ and (cat[(k["cid"], k["qi"])] == 2) == temporal]
            P = popcat.get((s_, temporal), 0)
            jy += P * s_.endswith("judge_yes")
            if not its:
                continue
            n_aud += len(its)
            num += P * sum(ann[pid]["answerable"] for pid, _ in its) / len(its)
            agree += P * sum(ann[pid]["answerable"] == bool(k["judge_ids"]) for pid, k in its) / len(its)
        by_temporal["temporal" if temporal else "non_temporal"] = {
            "n_audited": n_aud, "population": tot, "coverage_annotator": num / tot,
            "coverage_judge": jy / tot, "judge_agreement": agree / tot}

    out = {
        "post_hoc_by_temporal": by_temporal,
        "annotator": "Claude Opus 5.5 (model audit; not human; blinded to stratum, judge ids, citations)",
        "rubric": "identical to the judge prompt in locomo_provenance_validation.py",
        "strata": strata,
        "weighted": {"coverage_annotator": weighted(f_cov, per), "coverage_ci95": ci(boots["coverage"]),
                     "judge_agreement": weighted(f_jag, per), "judge_agreement_ci95": ci(boots["judge_agreement"]),
                     "citation_agreement": weighted(f_cag, per),
                     "citation_agreement_ci95": ci(boots["citation_agreement"]),
                     "judge_precision": tp / (tp + fp), "judge_recall": tp / (tp + fn),
                     "citation_precision": ctp / (ctp + cfp), "citation_recall": ctp / (ctp + cfn)},
        "sensitivity": sensitivity,
        "judge_coverage_reported": yes / n_ok,
        "excluded_question": {"failed": failed, "n_judged": n_ok,
                              "coverage_if_counted_no": yes / (n_ok + 1),
                              "coverage_if_counted_yes": (yes + 1) / (n_ok + 1)},
        "prediction": key.get("prediction", "agreement strata >= 80%; disagreement strata >= 50% side with judge; "
                                            "weighted coverage within +-8 pp of 74.3%"),
        "kill": "weighted judge agreement < 70%",
        "per_item": per,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}, indent=1))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
