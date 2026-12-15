"""Task 3 reproduction check (design/prespec_task3_selection.md, section 7).

Compares every value in each committed result file with the Task 3 rerun by exact
equality, before any new number is read:

    results/neurips/study_results.json       vs  results/neurips/study_results_task3.json
    results/neurips/per_question_records.jsonl vs results/neurips/per_question_records_task3.jsonl
    results/neurips/squad_stream_results.json  vs  results/neurips/squad_stream_results_task3.json
    results/naacl/locomo_stream_results.json   vs  results/naacl/locomo_stream_results_task3.json

Every key path in a committed JSON must exist in the rerun with an identical value
(floats compared with ==). The one value allowed to differ is `ceiling_check.n_cells`,
a count of the cells checked, which grows by design when two columns are added; it must
equal the old count times 7/5. The rerun's records file, filtered to the committed cells,
must equal the committed records file line for line.

It also runs the pipeline checks of section 5 on the rerun: no ceiling violations,
oracle recall equal to the retention rate in every cell, and, under uninformative
synthetic queries, bm25 selecting exactly the ids recency selects.

Prints a report and exits non-zero on any mismatch. Writes nothing.

    .venv/bin/python neurips_experiments/task3_reproduction_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEU = ROOT / "results" / "neurips"
NAA = ROOT / "results" / "naacl"

PAIRS = [
    (NEU / "study_results.json", NEU / "study_results_task3.json"),
    (NEU / "squad_stream_results.json", NEU / "squad_stream_results_task3.json"),
    (NAA / "locomo_stream_results.json", NAA / "locomo_stream_results_task3.json"),
]
EXPECTED_TO_GROW = ("ceiling_check", "n_cells")


def compare(old, new, path, diffs, n):
    if isinstance(old, dict):
        if not isinstance(new, dict):
            diffs.append((path, "type", old, new))
            return
        for k, v in old.items():
            if k not in new:
                diffs.append((path + (k,), "missing in rerun", v, None))
            else:
                compare(v, new[k], path + (k,), diffs, n)
    elif isinstance(old, list):
        if not isinstance(new, list) or len(old) != len(new):
            diffs.append((path, "list", old, new))
            return
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, path + (i,), diffs, n)
    else:
        n[0] += 1
        if path[-2:] == EXPECTED_TO_GROW:
            n[1].append((path, old, new))
        elif type(old) is not type(new) or old != new:
            diffs.append((path, "value", old, new))


def check_json(old_path, new_path):
    old = json.loads(old_path.read_text())
    new = json.loads(new_path.read_text())
    diffs, n = [], [0, []]
    compare(old, new, (), diffs, n)
    for path, a, b in n[1]:
        if b * 5 != a * 7:
            diffs.append((path, "n_cells should grow by 7/5", a, b))
    return old, new, diffs, n[0], n[1]


def check_records():
    old_lines = (NEU / "per_question_records.jsonl").read_text().splitlines()
    old_cells = set()
    for line in old_lines:
        r = json.loads(line)
        old_cells.add((r["informative"], r["retention"], r["selection"], r["k_memory"],
                       r["distractor_density"]))
    kept, new_records = [], []
    for line in (NEU / "per_question_records_task3.jsonl").read_text().splitlines():
        r = json.loads(line)
        new_records.append(r)
        if (r["informative"], r["retention"], r["selection"], r["k_memory"],
                r["distractor_density"]) in old_cells:
            kept.append(line)
    same = kept == old_lines
    return same, len(old_lines), len(kept), new_records


def pipeline_checks(study_new, squad_new, locomo_new, records):
    problems = []
    for name, d in (("synthetic", study_new), ("squad", squad_new), ("locomo", locomo_new)):
        if d["ceiling_check"]["violations"]:
            problems.append(f"{name}: ceiling violations {d['ceiling_check']['violations']}")
    for cond, rows in study_new["retention_selection_matrix"].items():
        for ret, cols in rows.items():
            if cols["oracle"]["recall"] != cols["oracle"]["retention_rate"]:
                problems.append(f"synthetic {cond}/{ret}: oracle recall != retention")
    for ret, cols in squad_new["matrix"].items():
        if cols["oracle"]["recall"] != cols["oracle"]["retention_rate"]:
            problems.append(f"squad {ret}: oracle recall != retention")
    for K, rows in locomo_new["grid"].items():
        for ret, cols in rows.items():
            if cols["oracle"]["recall"] != cols["oracle"]["retention"]:
                problems.append(f"locomo K={K} {ret}: oracle recall != retention")
    sel = {}
    for r in records:
        if not r["informative"]:
            sel[(r["retention"], r["selection"], r["episode_id"], r["question_id"])] = r["selected_ids"]
    n = bad = 0
    for (ret, s, e, q), ids in sel.items():
        if s == "bm25":
            n += 1
            bad += ids != sel[(ret, "recency", e, q)]
    if n == 0 or bad:
        problems.append(f"uninformative bm25 vs recency: {bad} of {n} differ")
    return problems, n


def main() -> int:
    ok = True
    loaded = []
    for old_path, new_path in PAIRS:
        _, new, diffs, n_values, grown = check_json(old_path, new_path)
        loaded.append(new)
        print(f"{old_path.relative_to(ROOT)}: {n_values} committed values, "
              f"{len(diffs)} mismatches")
        for path, a, b in grown:
            print(f"  by design: {'.'.join(map(str, path))} {a} -> {b}")
        for d in diffs[:20]:
            print("  MISMATCH", d)
        ok &= not diffs

    same, n_old, n_kept, records = check_records()
    print(f"results/neurips/per_question_records.jsonl: {n_old} committed records, "
          f"{n_kept} matching-cell records in rerun, identical line for line: {same}")
    ok &= same

    problems, n_bm25 = pipeline_checks(loaded[0], loaded[1], loaded[2], records)
    print(f"pipeline checks: {len(problems)} problems "
          f"(uninformative bm25 == recency on {n_bm25} questions)")
    for p in problems:
        print("  PROBLEM", p)
    ok &= not problems

    print("REPRODUCTION OK" if ok else "REPRODUCTION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
