"""Score the two human labellings of the LoCoMo retention audit (onboarding Task 2).

INPUTS (all committed; no dataset text is read)
    results/naacl/human_audit/labels_annotator_{A,B}.csv   frozen label-only copies, written by
        human_audit_freeze.py and pushed in 794ca13 before any audit key was opened.
        Annotator A is an author; Annotator B is external.
    results/naacl/judge_audit/key.json          stratum, judge ids, citing ids, population
    results/naacl/judge_audit/annotations.json  the model-labelled audit (Claude Opus 5.5)

DEFINITIONS (taken unchanged from locomo_judge_audit.py)
    judge label     = the Gemini judge selected at least one valid note  (bool(judge_ids))
    citation label  = some note cites the evidence turn                  (bool(citing_ids))
    model audit     = annotations[pid]["answerable"] (strict; partial support = no)
    coverage        = population-weighted answerable rate over the 4 strata
                      (provenance x judge), weights = stratum population / 1,121
    bootstrap       = 5,000 draws, seed 20261012, resampling items within each stratum;
                      percentile CI with locomo_judge_audit.py's index convention.
    Also reported: a conversation-clustered CI (as locomo_judge_audit_cluster.py).

REPORTED
    A vs B: Cohen's kappa (bootstrap CI) and raw agreement over the 80 items.
    Each annotator vs judge, citation rule and model audit: kappa and raw agreement over the
        80 items (sample statistics: the sample is 20 per stratum, so judge and citation labels
        are 50/50 by design), plus population-weighted agreement (the paper's R2 metric).
    Coverage for A, for B and on the items where A and B agree (per stratum, the yes rate
        among agreed items), each with CIs; both-yes / either-yes as bounds.
    Borderline items, and items tagged "date in question not in notes", separately.

USAGE
    python neurips_experiments/locomo_human_audit.py   -> results/naacl/locomo_human_audit.json
    The output is opened with mode "x": an existing result is never overwritten.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "naacl"
AUD = RES / "judge_audit"
LABELS = RES / "human_audit"
OUT = RES / "locomo_human_audit.json"
SEED = 20261012
N_BOOT = 5000
ANNOTATORS = ("A", "B")
REFERENCES = ("judge", "citation", "model_audit")
DATE_IN_QUESTION = "date in question not in notes"
PREDICTION = {"text": "Dec 4: I predict human coverage will be higher than 53%, roughly between 68% and 74%.",
              "written": "2026-12-04", "emailed": "2026-12-04", "committed": "2026-12-16 (794ca13)",
              "by": "Annotator A", "range": [0.68, 0.74], "floor": 0.53}


# ---------------------------------------------------------------- loading
def read_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["label"] not in ("yes", "no"):
            raise ValueError(f"{path}: bad label {r['label']!r} for {r['item']}")
    return {r["item"]: r for r in rows}


def load(labels_dir=LABELS, aud_dir=AUD):
    key = json.loads((Path(aud_dir) / "key.json").read_text())
    ann = json.loads((Path(aud_dir) / "annotations.json").read_text())
    lab = {a: read_labels(Path(labels_dir) / f"labels_annotator_{a}.csv") for a in ANNOTATORS}
    pids = sorted(key["items"])
    for a in ANNOTATORS:
        if sorted(lab[a]) != pids:
            raise ValueError(f"annotator {a}: items do not match key.json")
    items = []
    for pid in pids:
        k = key["items"][pid]
        items.append({
            "pid": pid, "stratum": k["stratum"], "cid": k["cid"],
            "A": lab["A"][pid]["label"] == "yes", "B": lab["B"][pid]["label"] == "yes",
            "judge": bool(k["judge_ids"]), "citation": bool(k["citing_ids"]),
            "model_audit": bool(ann[pid]["answerable"]),
            "model_audit_partial": bool(ann[pid].get("partial")),
            "A_borderline": lab["A"][pid]["borderline"] == "true",
            "B_borderline": lab["B"][pid]["borderline"] == "true",
            "A_tag": lab["A"][pid]["tag"], "B_tag": lab["B"][pid]["tag"],
        })
    return items, key["population"]


# ---------------------------------------------------------------- statistics
def agreement(xs, a, b):
    return sum(x[a] == x[b] for x in xs) / len(xs)


def cohen_kappa(xs, a, b):
    """Cohen's kappa for two binary raters; None if chance agreement is 1 (undefined)."""
    n = len(xs)
    po = agreement(xs, a, b)
    pa, pb = sum(x[a] for x in xs) / n, sum(x[b] for x in xs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def confusion(xs, a, b):
    return {f"{a}_{'yes' if i else 'no'}__{b}_{'yes' if j else 'no'}":
            sum(x[a] == i and x[b] == j for x in xs) for i in (True, False) for j in (True, False)}


def by_stratum(xs):
    g = {}
    for x in xs:
        g.setdefault(x["stratum"], []).append(x)
    return g


def weighted(xs, pop, f):
    """Population-weighted mean of a per-stratum statistic f; None if f is undefined anywhere."""
    N = sum(pop.values())
    g = by_stratum(xs)
    if set(g) != set(pop):
        return None
    total = 0.0
    for s, ys in g.items():
        v = f(ys)
        if v is None:
            return None
        total += pop[s] / N * v
    return total


def rate(field):
    return lambda ys: sum(y[field] for y in ys) / len(ys)


def agree_rate(a, b):
    return lambda ys: sum(y[a] == y[b] for y in ys) / len(ys)


def agreed_yes_rate(ys):
    """Yes rate among the items where A and B agree; None if they agree on none."""
    zs = [y for y in ys if y["A"] == y["B"]]
    return sum(y["A"] for y in zs) / len(zs) if zs else None


def both_yes(ys):
    return sum(y["A"] and y["B"] for y in ys) / len(ys)


def either_yes(ys):
    return sum(y["A"] or y["B"] for y in ys) / len(ys)


def ci(v):
    """Percentile interval, index convention of locomo_judge_audit.py."""
    v = sorted(v)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


def stratified_draws(xs, n_boot=N_BOOT, seed=SEED):
    """Strata in first-occurrence (item) order and one shared RNG, exactly as
    locomo_judge_audit.score(), so the model-audit row reproduces its committed CIs."""
    rng = random.Random(seed)
    g = by_stratum(xs)
    for _ in range(n_boot):
        yield [ys[rng.randrange(len(ys))] for ys in g.values() for _ in ys]


def cluster_draws(xs, n_boot=N_BOOT, seed=SEED):
    """Resample conversations; skip draws missing a stratum (as locomo_judge_audit_cluster.py)."""
    rng = random.Random(seed)
    convs = sorted({x["cid"] for x in xs})
    n_strata = len({x["stratum"] for x in xs})
    for _ in range(n_boot):
        draw = [convs[rng.randrange(len(convs))] for _ in convs]
        ys = [x for c in draw for x in xs if x["cid"] == c]
        if len({y["stratum"] for y in ys}) == n_strata:
            yield ys


def boot(stats, draws):
    """stats: name -> fn(draw) -> value or None. Returns name -> (CI, n_draws_used)."""
    vals = {k: [] for k in stats}
    for d in draws:
        for k, fn in stats.items():
            v = fn(d)
            if v is not None:
                vals[k].append(v)
    return {k: {"ci95": ci(v), "n_draws_used": len(v)} for k, v in vals.items()}


# ---------------------------------------------------------------- analysis
def pair_stats(xs, pop, a, b):
    return {"n": len(xs), "kappa": cohen_kappa(xs, a, b), "raw_agreement": agreement(xs, a, b),
            "weighted_agreement": weighted(xs, pop, agree_rate(a, b)), "confusion": confusion(xs, a, b)}


def analyse(items, pop, n_boot=N_BOOT, seed=SEED):
    pairs = [("A", "B")] + [(a, r) for a in ANNOTATORS for r in REFERENCES]
    stats, boot_fns = {}, {}
    for a, b in pairs:
        name = f"{a}_vs_{b}"
        stats[name] = pair_stats(items, pop, a, b)
        boot_fns[f"{name}.kappa"] = lambda d, a=a, b=b: cohen_kappa(d, a, b)
        boot_fns[f"{name}.raw_agreement"] = lambda d, a=a, b=b: agreement(d, a, b)
        boot_fns[f"{name}.weighted_agreement"] = lambda d, a=a, b=b: weighted(d, pop, agree_rate(a, b))

    cov_fns = {"A": rate("A"), "B": rate("B"), "agreed_items": agreed_yes_rate,
               "both_yes": both_yes, "either_yes": either_yes, "model_audit": rate("model_audit")}
    coverage = {k: {"point": weighted(items, pop, f)} for k, f in cov_fns.items()}
    for k, f in cov_fns.items():
        boot_fns[f"coverage.{k}"] = lambda d, f=f: weighted(d, pop, f)

    sb = boot(boot_fns, stratified_draws(items, n_boot, seed))
    cb = boot({k: v for k, v in boot_fns.items() if k.startswith("coverage.")},
              cluster_draws(items, n_boot, seed))
    for name in stats:
        for m in ("kappa", "raw_agreement", "weighted_agreement"):
            stats[name][f"{m}_ci95"] = sb[f"{name}.{m}"]["ci95"]
        stats[name]["kappa_n_draws_used"] = sb[f"{name}.kappa"]["n_draws_used"]
    for k in coverage:
        coverage[k]["ci95_stratified"] = sb[f"coverage.{k}"]["ci95"]
        coverage[k]["ci95_conversation_cluster"] = cb[f"coverage.{k}"]["ci95"]
        coverage[k]["n_draws_used"] = {"stratified": sb[f"coverage.{k}"]["n_draws_used"],
                                       "cluster": cb[f"coverage.{k}"]["n_draws_used"]}

    g = by_stratum(items)
    strata = {s: {"n_audited": len(ys), "population": pop[s],
                  "A_yes_rate": rate("A")(ys), "B_yes_rate": rate("B")(ys),
                  "model_audit_yes_rate": rate("model_audit")(ys),
                  "A_B_agreement": agreement(ys, "A", "B"),
                  "n_agreed": sum(y["A"] == y["B"] for y in ys),
                  "agreed_yes_rate": agreed_yes_rate(ys)} for s, ys in sorted(g.items())}
    return stats, coverage, strata


def item_view(x):
    return {k: x[k] for k in ("pid", "stratum", "A", "B", "model_audit", "judge", "citation",
                              "A_tag", "B_tag")}


def build(items, pop, n_boot=N_BOOT, seed=SEED):
    stats, coverage, strata = analyse(items, pop, n_boot, seed)
    date_q = [x for x in items if DATE_IN_QUESTION in (x["A_tag"], x["B_tag"])]
    rest = [x for x in items if x not in date_q]
    s_rest, c_rest, _ = analyse(rest, pop, n_boot, seed)
    tags = sorted({x[f"{a}_tag"] for x in items for a in ANNOTATORS} - {""})
    lo, hi = PREDICTION["range"]
    return {
        "description": "Human labels for the LoCoMo retention audit (Task 2). Annotator A is an author; "
                       "Annotator B is external. Labels frozen and pushed (794ca13) before the audit key "
                       "was opened.",
        "config": {"seed": seed, "n_boot": n_boot, "population": pop, "n_items": len(items),
                   "labels": ["results/naacl/human_audit/labels_annotator_A.csv",
                              "results/naacl/human_audit/labels_annotator_B.csv"],
                   "definitions": {"judge": "bool(key.items[pid].judge_ids)",
                                   "citation": "bool(key.items[pid].citing_ids)",
                                   "model_audit": "annotations[pid].answerable (strict)",
                                   "coverage": "population-weighted yes rate over the 4 strata, as "
                                               "locomo_judge_audit.py weighted.coverage_annotator",
                                   "agreed_items": "per stratum, yes rate among items where A == B, "
                                                   "then population-weighted",
                                   "kappa": "Cohen's kappa over the 80 audited items (unweighted; "
                                            "the sample is 20 per stratum)",
                                   "weighted_agreement": "population-weighted agreement, as "
                                                         "locomo_judge_audit.py weighted.judge_agreement"},
                   "ci": "stratified: resample items within stratum; conversation_cluster: resample "
                         "the 10 conversations, drop draws missing a stratum. Draws where a statistic "
                         "is undefined (kappa with one label only; a stratum with no agreed items) "
                         "are dropped and counted in n_draws_used."},
        "agreement": stats,
        "coverage": coverage,
        "reference_coverage": {"judge_reported": 0.7430865298840321,
                               "citation_reported": 0.8171275646743978,
                               "model_audit_reported": 0.5285013380909902,
                               "sources": "locomo_provenance_validation.json coverage.*.rate; "
                                          "locomo_judge_audit.json weighted.coverage_annotator"},
        "strata": strata,
        "a_b_disagreements": [item_view(x) for x in items if x["A"] != x["B"]],
        "borderline": {a: [item_view(x) for x in items if x[f"{a}_borderline"]] for a in ANNOTATORS},
        "tagged_items": {t: [item_view(x) for x in items if t in (x["A_tag"], x["B_tag"])] for t in tags},
        "date_in_question_items": {
            "tag": DATE_IN_QUESTION, "items": [item_view(x) for x in date_q],
            "sensitivity_excluding_them": {
                "n_items": len(rest),
                "A_vs_B": {k: s_rest["A_vs_B"][k] for k in ("kappa", "kappa_ci95", "raw_agreement")},
                "coverage": {k: {"point": c_rest[k]["point"], "ci95_stratified": c_rest[k]["ci95_stratified"]}
                             for k in ("A", "B", "agreed_items")}}},
        "prediction": dict(PREDICTION, outcome={
            k: {"coverage": coverage[k]["point"], "above_floor": coverage[k]["point"] > PREDICTION["floor"],
                "in_range": lo <= coverage[k]["point"] <= hi}
            for k in ("A", "B", "agreed_items")}),
        "per_item": [{k: x[k] for k in ("pid", "stratum", "cid", "A", "B", "judge", "citation",
                                         "model_audit", "A_tag", "B_tag")} for x in items],
    }


def main():
    items, pop = load()
    out = build(items, pop)
    with open(OUT, "x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps({k: out[k] for k in ("agreement", "coverage", "prediction")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
