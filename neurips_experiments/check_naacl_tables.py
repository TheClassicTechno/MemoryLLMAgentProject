"""Check the nine hand-laid NAACL tables against the result JSONs.

The nine tables listed below were reformatted by hand for the
two-column ACL layout, so no script regenerates them. This script closes that gap: it parses
every number in each table body (and the numbers quoted in each caption), looks up the value
that number is supposed to be, and checks it AT THE PRINTED PRECISION.

    tab_matrix, tab_uninformative   results/neurips/study_results.json  retention_selection_matrix
    tab_budget                      study_results.json  budget_sweep        (jaccard = "query")
    tab_density                     study_results.json  distractor_sweep    (jaccard)
    tab_delay                       study_results.json  delay_analysis      (jaccard)
    tab_marking                     study_results.json  distractor_marking, marking_artifact_contrast
    tab_squad                       results/neurips/squad_stream_results.json
    tab_lme                         results/extensions/longmemeval_stream_results.json
    tab_locomo                      results/naacl/locomo_stream_results.json

Rows and columns are matched by their printed labels, not by position, so a swapped row or
column is a mismatch. A cell is OK when the printed string equals the JSON value formatted at
the printed number of decimals. The script only reports: it never edits a table.

Usage:  python neurips_experiments/check_naacl_tables.py [-v]
Exit status 0 if everything matches, 1 if any mismatch or unparseable cell is found.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "NAACL" / "submission" / "tables"
RES = ROOT / "results" / "neurips"

RET_ROWS = {"unbounded": "keep_all", "recency": "recency", "random": "random",
            "frequency": "frequency", "type-oracle": "type_oracle"}
SEL_COLS = {"rand": "random", "rec": "recency", "qry": "jaccard", "dns": "dense", "orc": "oracle"}
NUM = re.compile(r"^[+-]?\d+(\.\d+)?$")


class Report:
    def __init__(self):
        self.n_ok = {}
        self.problems = []   # (table, where, printed, expected, note)
        self.lines = []

    def ok(self, table, where, printed, expected):
        self.n_ok[table] = self.n_ok.get(table, 0) + 1
        self.lines.append(f"  ok        {table:<17} {where:<44} printed {printed:>7}   json {expected}")

    def bad(self, table, where, printed, expected, note=""):
        self.problems.append((table, where, printed, expected, note))
        self.lines.append(f"  MISMATCH  {table:<17} {where:<44} printed {printed:>7}   json {expected} {note}")


def decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def compare(rep: Report, table: str, where: str, printed: str, value: float, scale: float = 100.0,
            signed: bool = False):
    """Compare a printed number to `value * scale` at the printed precision."""
    if not NUM.match(printed):
        rep.bad(table, where, printed, "-", "(not a number)")
        return
    d = decimals(printed)
    exact = value * scale
    want = f"{exact:+.{d}f}" if signed else f"{exact:.{d}f}"
    if printed == want:
        rep.ok(table, where, printed, want)
    elif abs(float(printed) - exact) <= 0.5 * 10 ** (-d) + 1e-9:
        # Printed value is within half a unit of the true one: a rounding tie, not an error.
        rep.ok(table, where, printed, f"{want} (tie; exact {exact!r})")
    else:
        rep.bad(table, where, printed, f"{want} (exact {exact!r})")


def compare_int(rep: Report, table: str, where: str, printed, expected):
    if printed is None:
        rep.bad(table, where, "(missing)", expected, "(caption value not found)")
    elif int(printed) == int(expected):
        rep.ok(table, where, str(printed), expected)
    else:
        rep.bad(table, where, str(printed), expected)


# ---------------------------------------------------------------- parsing

def read_table(name: str):
    text = "\n".join(l for l in (TABLES / f"{name}.tex").read_text().splitlines()
                     if not l.lstrip().startswith("%"))
    header = text.split("\\toprule", 1)[1].split("\\midrule", 1)[0]
    body = text.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    caption = text.split("\\caption{", 1)[1].split("\\label{", 1)[0]
    split_rows = lambda s: [r for r in (x.strip() for x in re.split(r"\\\\", s)) if r]
    return ([[c.strip() for c in r.split("&")] for r in split_rows(header)][0],
            [[c.strip() for c in r.split("&")] for r in split_rows(body)],
            caption)


def textsc(cell: str):
    m = re.search(r"\\textsc\{([^}]*)\}", cell)
    return m.group(1) if m else None


def grid(rep, table, row_key, col_key, lookup, expect_rows, expect_cols, label_cols=1, signed=False):
    """Check a body whose first `label_cols` cells are labels and the rest are numbers.

    row_key(cells) -> row id; col_key(header_cell) -> column id; lookup(row_id, col_id) -> fraction.
    """
    header, rows, caption = read_table(table)
    cols = [col_key(c) for c in header[label_cols:]]
    if sorted(map(str, cols)) != sorted(map(str, expect_cols)):
        rep.bad(table, "header columns", str(cols), str(expect_cols), "(unexpected columns)")
    got_rows = [row_key(r) for r in rows]
    if sorted(map(str, got_rows)) != sorted(map(str, expect_rows)):
        rep.bad(table, "row labels", str(got_rows), str(expect_rows), "(unexpected rows)")
    for r, rid in zip(rows, got_rows):
        if len(r) != label_cols + len(cols):
            rep.bad(table, f"row {rid}", f"{len(r)} cells", f"{label_cols + len(cols)}", "(wrong cell count)")
            continue
        for cid, printed in zip(cols, r[label_cols:]):
            try:
                value = lookup(rid, cid)
            except (KeyError, TypeError) as e:
                rep.bad(table, f"{rid} / {cid}", printed, "-", f"(no JSON value: {e!r})")
                continue
            compare(rep, table, f"{rid} / {cid}", printed, value, signed=signed)
    return caption


def first_int(pattern, text):
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- tables

def main() -> int:
    verbose = "-v" in sys.argv
    study = json.loads((RES / "study_results.json").read_text())
    squad = json.loads((RES / "squad_stream_results.json").read_text())
    # Preserve offline checks without SQuAD source text. The separate replay
    # in review_dec25/verify_paper.py also checks these against raw inputs.
    corrected = json.loads((ROOT / "review_dec25/random_control.json").read_text())
    for source in ("synthetic", "squad"):
        row = corrected[source]["primary"]
        if row["hits"] / row["n"] != row["recall"] or row != corrected[source]["runs"][0]:
            raise ValueError(f"Inconsistent random control for {source}")
    M = study["retention_selection_matrix"]
    cfg = study["config"]
    rep = Report()
    rets = list(RET_ROWS.values())
    ret_key = lambda cells: RET_ROWS[textsc(cells[0])]

    def sel_col(c):
        t = textsc(c)
        return SEL_COLS[t] if t in SEL_COLS else ("retention" if c.startswith("Ret.") else c)

    # ---- tab_matrix / tab_uninformative
    for name, cond in (("tab_matrix", "informative"), ("tab_uninformative", "uninformative")):
        def look(r, c, cond=cond):
            if r == c == "random":
                return corrected["synthetic"]["primary"]["recall"]
            cell = M[cond][r]
            return cell["oracle"]["retention_rate"] if c == "retention" else cell[c]["recall"]
        cap = grid(rep, name, ret_key, sel_col, look, rets,
                   list(SEL_COLS.values()) + ["retention"])
        if name == "tab_matrix":
            ex = M[cond]["recency"]["random"]
            compare_int(rep, name, "caption K", first_int(r"K\{=\}(\d+)", cap), cfg["k_memory"])
            compare_int(rep, name, "caption k", first_int(r"\bk\{=\}(\d+)", cap), cfg["k_retrieval"])
            compare_int(rep, name, "caption queries per cell", first_int(r"(\d+) queries per cell", cap), ex["n_questions"])
            compare_int(rep, name, "caption episodes", first_int(r"same (\d+) episodes", cap), ex["n_episodes"])

    # ---- tab_budget
    ks = ["2", "3", "5", "10", "20"]
    cap = grid(rep, "tab_budget", ret_key, lambda c: re.search(r"K\{=\}(\d+)", c).group(1),
               lambda r, k: study["budget_sweep"][k][r]["jaccard"]["recall"], rets, ks)
    compare_int(rep, "tab_budget", "caption k", first_int(r"\bk\{=\}(\d+)", cap), cfg["k_retrieval"])

    # ---- tab_density
    dens = ["0.1", "0.3", "0.5", "0.7"]
    cap = grid(rep, "tab_density", ret_key, lambda c: re.search(r"d\{=\}([\d.]+)", c).group(1),
               lambda r, d: study["distractor_sweep"][d][r]["jaccard"]["recall"], rets, dens)
    compare_int(rep, "tab_density", "caption K", first_int(r"K\{=\}(\d+)", cap), cfg["k_memory"])

    # ---- tab_delay
    buckets = ["0-2", "3-5", "6-9"]
    cap = grid(rep, "tab_delay", ret_key, lambda c: c.replace("--", "-"),
               lambda r, b: study["delay_analysis"][r]["jaccard"][b]["recall"], rets, buckets)
    compare_int(rep, "tab_delay", "caption K", first_int(r"K\{=\}(\d+)", cap), cfg["k_memory"])
    m = re.search(r"n = (\d+) / (\d+) / (\d+)", cap)
    for i, b in enumerate(buckets):
        # The caption's n is the per-bucket query count; it must be the same in every row.
        ns = {study["delay_analysis"][r]["jaccard"][b]["n"] for r in rets}
        compare_int(rep, "tab_delay", f"caption n[{b}]", m.group(i + 1) if m else None, ns.pop() if len(ns) == 1 else -1)

    # ---- tab_marking (two label columns: retention, distractors)
    dm = study["distractor_marking"]
    mk_cols = {"recency": "recency", "query": "jaccard", "oracle": "oracle"}
    cap = grid(
        rep, "tab_marking", lambda cells: (RET_ROWS[textsc(cells[0])], cells[1]),
        lambda c: mk_cols[textsc(c)],
        lambda rid, c: dm[rid[1]]["uninformative"][rid[0]][c]["recall"],
        [(r, lab) for r in ("keep_all", "recency") for lab in ("unmarked", "marked")],
        list(mk_cols.values()), label_cols=2)
    found = re.findall(r"\$([+-]\d+\.\d)\$ pp \$\[([+-]\d+\.\d), ([+-]\d+\.\d)\]\$", cap)
    for ret, trio in zip(("keep_all", "recency"), found + [None] * 2):
        c = study["marking_artifact_contrast"][ret]
        for label, printed, val in (("diff", trio and trio[0], c["diff"]),
                                    ("ci low", trio and trio[1], c["ci95"][0]),
                                    ("ci high", trio and trio[2], c["ci95"][1])):
            where = f"caption contrast {ret} {label}"
            if printed is None:
                rep.bad("tab_marking", where, "(missing)", f"{val * 100:+.1f}", "(caption value not found)")
            else:
                compare(rep, "tab_marking", where, printed, val, signed=True)
    if len(found) != 2:
        rep.bad("tab_marking", "caption contrasts", f"{len(found)} found", "2")

    # ---- tab_squad
    sc = squad["config"]
    sq_look = lambda r, c: (corrected["squad"]["primary"]["recall"] if r == c == "random" else squad["matrix"][r]["oracle"]["retention_rate"] if c == "retention"
                            else squad["matrix"][r][c]["recall"])
    cap = grid(rep, "tab_squad", ret_key, sel_col, sq_look, rets, list(SEL_COLS.values()) + ["retention"])
    compare_int(rep, "tab_squad", "caption K", first_int(r"K\{=\}(\d+)", cap), sc["k_memory"])
    compare_int(rep, "tab_squad", "caption k", first_int(r"\bk\{=\}(\d+)", cap), sc["k_retrieval"])
    compare_int(rep, "tab_squad", "caption questions", first_int(r"(\d+) questions from SQuAD", cap), sc["n_questions"])
    compare_int(rep, "tab_squad", "caption cells (ceiling holds in all)", first_int(r"holds in all (\d+) cells", cap),
                squad["ceiling_check"]["n_cells"])
    if squad["ceiling_check"]["violations"]:
        rep.bad("tab_squad", "caption claim 'ceiling holds in all cells'",
                f"{len(squad['ceiling_check']['violations'])} violations in JSON", "0")

    # ---- tab_lme (LongMemEval). Rows are budgets K plus the unbounded row; Access and Query are the
    # paper-order terms of the decomposition (pp), "--" in the unbounded row.
    lme = json.loads((ROOT / "results" / "extensions" / "longmemeval_stream_results.json").read_text())
    header, rows, cap = read_table("tab_lme")
    want_header = ["$K$", "Ret.", "\\textsc{dns}", "Access", "Query"]
    if header != want_header:
        rep.bad("tab_lme", "header", str(header), str(want_header), "(unexpected columns)")
    got_rows = [r[0] for r in rows]
    if got_rows != ["25", "50", "100", "200", "$\\infty$"]:
        rep.bad("tab_lme", "row labels", str(got_rows), "25, 50, 100, 200, inf", "(unexpected rows)")
    for r in rows:
        if len(r) != 5:
            rep.bad("tab_lme", f"row {r[0]}", f"{len(r)} cells", "5", "(wrong cell count)")
            continue
        unb = r[0] == "$\\infty$"
        if not unb and r[0] not in lme["grid"]:
            continue  # already reported under "row labels"
        cell = lme["grid"]["50"]["keep_all"] if unb else lme["grid"][r[0]]["recency"]
        compare(rep, "tab_lme", f"{r[0]} / retention", r[1], cell["oracle"]["retention"])
        compare(rep, "tab_lme", f"{r[0]} / dense", r[2], cell["dense"]["recall"])
        if unb:
            for name, printed in (("access", r[3]), ("query", r[4])):
                if printed != "--":
                    rep.bad("tab_lme", f"inf / {name}", printed, "--")
                else:
                    rep.ok("tab_lme", f"inf / {name}", printed, "--")
            # keep_all does not depend on K: the unbounded row must be identical at every K.
            for K in lme["grid"]:
                if lme["grid"][K]["keep_all"] != cell:
                    rep.bad("tab_lme", f"keep_all at K={K}", "-", "identical to K=50", "(keep_all varies with K)")
            continue
        po = lme["contrasts"][r[0]]["all"]["paper_order"]
        for name, printed, key in (("access", r[3], "access"), ("query", r[4], "query_awareness")):
            compare(rep, "tab_lme", f"{r[0]} / {name}", printed.strip("$"), po[key]["diff"], signed=True)
    lc = lme["config"]
    compare_int(rep, "tab_lme", "caption questions", first_int(r"\((\d+) questions", cap), lc["n_questions"])
    compare_int(rep, "tab_lme", "caption k", first_int(r"\bk\{=\}(\d+)", cap), lc["k_retrieval"])
    m = re.search(r"mixed contrast is \$([+-][\d.]+)\$ at every", cap)
    for K in lme["contrasts"]:
        ck = lme["contrasts"][K]["all"]
        if m:
            compare(rep, "tab_lme", f"caption mixed K={K}", m.group(1),
                    ck["mixed_keepall_dense_vs_recency_recency"]["diff"], signed=True)
        else:
            rep.bad("tab_lme", "caption mixed", "(missing)", "-", "(caption value not found)")
        if "reverse order access is\n0 at every" in cap or "reverse order access is 0 at every" in cap:
            if ck["reverse_order"]["access"]["diff"] == 0.0:
                rep.ok("tab_lme", f"caption reverse access K={K}", "0", "0.0")
            else:
                rep.bad("tab_lme", f"caption reverse access K={K}", "0", ck["reverse_order"]["access"]["diff"])
        else:
            rep.bad("tab_lme", "caption reverse access", "(missing)", "0", "(caption claim not found)")

    # ---- tab_locomo. Columns: K | raw Ret. DNS Access Query | observations Ret. DNS.
    # read_table() keeps only the last header line (the one after \cmidrule) as the header row.
    loc = json.loads((ROOT / "results" / "naacl" / "locomo_stream_results.json").read_text())
    text = (TABLES / "tab_locomo.tex").read_text()
    header_block = text.split("\\toprule", 1)[1].split("\\midrule", 1)[0]
    last_header = [c.strip() for c in header_block.split("\\cmidrule")[-1].split("\n", 1)[1].split("\\\\")[0].split("&")]
    want = ["$K$", "Ret.", "\\textsc{dns}", "Access", "Query", "Ret.", "\\textsc{dns}"]
    if last_header != want or "\\multicolumn{4}{c}{Raw turns} & \\multicolumn{2}{c}{Observations}" not in header_block:
        rep.bad("tab_locomo", "header", str(last_header), str(want), "(unexpected columns)")
    _, rows, cap = read_table("tab_locomo")
    got_rows = [r[0] for r in rows]
    if got_rows != ["25", "50", "100", "200", "$\\infty$"]:
        rep.bad("tab_locomo", "row labels", str(got_rows), "25, 50, 100, 200, inf", "(unexpected rows)")
    G, C, OB = loc["grid"], loc["contrasts"], loc["compressed"]
    for r in rows:
        if len(r) != 7:
            rep.bad("tab_locomo", f"row {r[0]}", f"{len(r)} cells", "7", "(wrong cell count)")
            continue
        if r[0] == "$\\infty$":
            ka = G["50"]["keep_all"]
            for K in G:
                if G[K]["keep_all"] != ka:
                    rep.bad("tab_locomo", f"keep_all at K={K}", "-", "identical to K=50", "(keep_all varies with K)")
            compare(rep, "tab_locomo", "inf / raw retention", r[1], ka["oracle"]["retention"])
            compare(rep, "tab_locomo", "inf / raw dense", r[2], ka["dense"]["recall"])
            for name, printed in (("access", r[3]), ("query", r[4])):
                (rep.ok if printed == "--" else rep.bad)("tab_locomo", f"inf / {name}", printed, "--")
            compare(rep, "tab_locomo", "inf / obs retention", r[5], OB["keep_all_evidence_coverage"]["retention"])
            compare(rep, "tab_locomo", "inf / obs dense", r[6], OB["keep_all_dense"]["recall"])
            continue
        K = r[0]
        if K not in G:
            continue  # already reported under "row labels"
        compare(rep, "tab_locomo", f"{K} / raw retention", r[1], G[K]["recency"]["oracle"]["retention"])
        compare(rep, "tab_locomo", f"{K} / raw dense", r[2], G[K]["recency"]["dense"]["recall"])
        compare(rep, "tab_locomo", f"{K} / access", r[3].strip("$"), C[K]["access_keepall_dense_vs_recency_dense"]["diff"], signed=True)
        compare(rep, "tab_locomo", f"{K} / query", r[4].strip("$"), C[K]["query_awareness_recency_dense_vs_recency_recency"]["diff"], signed=True)
        compare(rep, "tab_locomo", f"{K} / obs retention", r[5], OB[K]["oracle"]["retention"])
        compare(rep, "tab_locomo", f"{K} / obs dense", r[6], OB[K]["dense"]["recall"])
    lcfg = loc["config"]
    compare_int(rep, "tab_locomo", "caption conversations", first_int(r"\((\d+) conversations", cap), lcfg["n_conversations"])
    compare_int(rep, "tab_locomo", "caption questions", first_int(r"conversations, (\d+)\{,\}", cap) * 1000
                + first_int(r"\{,\}(\d+) questions", cap) if first_int(r"\{,\}(\d+) questions", cap) is not None else None,
                lcfg["n_questions"])
    compare_int(rep, "tab_locomo", "caption k", first_int(r"\bk\{=\}(\d+)", cap), lcfg["k_retrieval"])
    m = re.search(r"mixed contrast is \$([+-][\d.]+)\$ at every", cap)
    flat = " ".join(cap.split())
    for K in G:
        if m:
            compare(rep, "tab_locomo", f"caption mixed K={K}", m.group(1),
                    C[K]["mixed_keepall_dense_vs_recency_recency"]["diff"], signed=True)
        else:
            rep.bad("tab_locomo", "caption mixed", "(missing)", "-", "(caption value not found)")
        # Reverse order: access = keep_all+recency minus recency+recency (no stored field; from the grid).
        rev = G[K]["keep_all"]["recency"]["recall"] - G[K]["recency"]["recency"]["recall"]
        if "reverse order access is 0 at every" not in flat:
            rep.bad("tab_locomo", "caption reverse access", "(missing)", "0", "(caption claim not found)")
        elif rev == 0.0:
            rep.ok("tab_locomo", f"caption reverse access K={K}", "0", "0.0")
        else:
            rep.bad("tab_locomo", f"caption reverse access K={K}", "0", rev)

    # ---------------------------------------------------------------- report
    if verbose:
        print("\n".join(rep.lines))
        print()
    tables = ["tab_matrix", "tab_uninformative", "tab_budget", "tab_density", "tab_delay", "tab_marking", "tab_squad", "tab_lme", "tab_locomo"]
    for t in tables:
        n_bad = sum(1 for p in rep.problems if p[0] == t)
        print(f"{t:<18} {rep.n_ok.get(t, 0):>3} values match   {n_bad} mismatches")
    total_ok, total_bad = sum(rep.n_ok.values()), len(rep.problems)
    print(f"\nTOTAL {total_ok} values match, {total_bad} mismatches")
    if rep.problems:
        print("\nMISMATCHES (tables were not modified):")
        for t, where, printed, expected, note in rep.problems:
            print(f"  {t}: {where}: table prints {printed}, JSON gives {expected} {note}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
