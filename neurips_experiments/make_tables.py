"""Emit NEURIPS/tables.tex directly from the saved result files.

Every table in the paper is generated here rather than typed by hand, so a number
in the manuscript cannot drift from the number in the results file. Re-run after
any change to the study and recompile.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "neurips"
OUT = ROOT / "NEURIPS" / "tables.tex"

RET = ["keep_all", "recency", "random", "frequency", "type_oracle"]
SEL = ["random", "recency", "jaccard", "dense", "oracle"]
RET_LABEL = {
    "keep_all": r"\textsc{unbounded}",
    "recency": r"\textsc{recency}",
    "random": r"\textsc{random}",
    "frequency": r"\textsc{frequency}",
    "type_oracle": r"\textsc{type-oracle}$^{\dagger}$",
}
SEL_LABEL = {
    "random": r"\textsc{random}", "recency": r"\textsc{recency}",
    "jaccard": r"\textsc{query}", "dense": r"\textsc{dense}", "oracle": r"\textsc{oracle}",
}


def pct(x) -> str:
    return f"{x*100:.1f}"


def matrix_table(m, cond, label, caption) -> str:
    rows = []
    for r in RET:
        cells = " & ".join(pct(m[cond][r][s]["recall"]) for s in SEL)
        rows.append(f"{RET_LABEL[r]} & {cells} & {pct(m[cond][r]['oracle']['retention_rate'])} \\\\")
    head = " & ".join(SEL_LABEL[s] for s in SEL)
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\small
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
Retention rule & {head} & Retention \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def main() -> None:
    d = json.loads((RES / "study_results.json").read_text())
    m = d["retention_selection_matrix"]
    parts = {}

    parts["matrix"] = (matrix_table(
        m, "informative", "tab:matrix",
        r"Required-fact recall (\%) under \emph{informative} queries, $K{=}5$, $k{=}3$, 600 queries "
        r"per cell on the same 300 episodes. ``Retention'' is the fraction of queries whose target "
        r"survived retention and upper-bounds every entry in its row. $^{\dagger}$\textsc{type-oracle} "
        r"reads the generator's labels and is privileged, not implementable by an agent. The 100\% "
        r"entries are a construction ceiling, not a performance result: an informative query "
        r"token-matches exactly one fact, so selection is exactly solvable when nothing was discarded."))

    parts["uninformative"] = (matrix_table(
        m, "uninformative", "tab:uninformative",
        r"The same grid under \emph{uninformative} queries, which name no fact. The \textsc{query} "
        r"column collapses onto \textsc{recency} exactly: with no discriminative token every fact "
        r"ties and the rule degenerates to its tie-break. \textsc{dense} does not collapse, but "
        r"gains nothing from the query either (\S\ref{sec:artifacts})."))

    # Distractor marking control
    dm = d["distractor_marking"]
    mk = d["marking_artifact_contrast"]
    rows = []
    for ret in ("keep_all", "recency"):
        for lab in ("unmarked", "marked"):
            c = dm[lab]["uninformative"][ret]
            rows.append(f"{RET_LABEL[ret]} & {lab} & {pct(c['recency']['recall'])} & "
                        f"{pct(c['jaccard']['recall'])} & {pct(c['oracle']['recall'])} \\\\")
    delta = " and ".join(
        f"${mk[r]['diff']*100:+.1f}$ pp $[{mk[r]['ci95'][0]*100:+.1f}, {mk[r]['ci95'][1]*100:+.1f}]$"
        for r in ("keep_all", "recency"))
    parts["marking"] = (f"""\\begin{{table}}[t]
\\centering
\\caption{{Distractor marking control, \\emph{{uninformative}} queries only. Prefixing distractors with a
literal marker string, as the original generator did, lifts the query-aware rule by {delta} while
leaving every other rule unchanged. The scorer is detecting the marker, not matching the query.}}
\\label{{tab:marking}}
\\small
\\begin{{tabular}}{{llrrr}}
\\toprule
Retention & Distractors & \\textsc{{recency}} & \\textsc{{query}} & \\textsc{{oracle}} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # Budget sweep
    bs = d["budget_sweep"]
    ks = ["2", "3", "5", "10", "20"]
    rows = []
    for r in RET:
        cells = " & ".join(pct(bs[k][r]["jaccard"]["recall"]) for k in ks)
        rows.append(f"{RET_LABEL[r]} & {cells} \\\\")
    parts["budget"] = (f"""\\begin{{table}}[t]
\\centering
\\caption{{Recall (\\%) under query-aware selection across memory budgets $K$, informative queries,
$k{{=}}3$. At $K \\le k$ nothing retained is withheld, so selection is inert and every rule ties.}}
\\label{{tab:budget}}
\\small
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Retention rule & $K{{=}}2$ & $K{{=}}3$ & $K{{=}}5$ & $K{{=}}10$ & $K{{=}}20$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # Distractor density
    ds = d["distractor_sweep"]
    dens = ["0.1", "0.3", "0.5", "0.7"]
    rows = []
    for r in RET:
        cells = " & ".join(pct(ds[x][r]["jaccard"]["recall"]) for x in dens)
        rows.append(f"{RET_LABEL[r]} & {cells} \\\\")
    parts["density"] = (f"""\\begin{{table}}[t]
\\centering
\\caption{{Recall (\\%) under query-aware selection as distractor density $d$ rises, $K{{=}}5$,
informative queries. Higher density \\emph{{benefits}} the privileged type-oracle, since more of the
stream is filtered before capacity is consumed, while recency retention is roughly unchanged.}}
\\label{{tab:density}}
\\small
\\begin{{tabular}}{{lrrrr}}
\\toprule
Retention rule & $d{{=}}0.1$ & $d{{=}}0.3$ & $d{{=}}0.5$ & $d{{=}}0.7$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # Delay
    da = d["delay_analysis"]
    buckets = ["0-2", "3-5", "6-9"]
    rows = []
    for r in RET:
        v = da[r]["jaccard"]
        cells = " & ".join(pct(v[b]["recall"]) for b in buckets)
        rows.append(f"{RET_LABEL[r]} & {cells} \\\\")
    ns = " / ".join(str(da["recency"]["jaccard"][b]["n"]) for b in buckets)
    parts["delay"] = (f"""\\begin{{table}}[t]
\\centering
\\caption{{Recall (\\%) under query-aware selection by delay, measured as the number of facts observed
after the target, $K{{=}}5$, informative queries ($n = {ns}$ queries per bucket). Selection is
oracle-equivalent in every row, so the decline is retention loss, not retrieval failure.}}
\\label{{tab:delay}}
\\small
\\begin{{tabular}}{{lrrr}}
\\toprule
Retention rule & 0--2 & 3--5 & 6--9 \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # LLM answer study
    L = json.loads((RES / "llm_answer_study.json").read_text())["conditions"]
    order = [("no_memory", "No memory"),
             ("bounded_recency", r"Bounded ($K{=}5$), \textsc{recency} selection"),
             ("bounded_query", r"Bounded ($K{=}5$), \textsc{query} selection"),
             ("full_context", "Full context (all 10 facts)"),
             ("oracle_fact", "Required fact alone")]
    rows = []
    for k, lab in order:
        v = L[k]
        ap = "---" if v["acc_given_fact_present"] is None else pct(v["acc_given_fact_present"])
        rows.append(f"{lab} & {pct(v['recall'])} & {pct(v['answer_accuracy'])} & {ap} \\\\")
    parts["llm"] = (f"""\\begin{{table}}[t]
\\centering
\\caption{{Answer accuracy (\\%) with FLAN-T5-large at the end of the pipeline, greedy decoding,
{L['no_memory']['n']} queries per condition drawn from the same seeded episodes, normalized exact
match. ``Acc.\\ $\\mid$ present'' conditions on the required fact having reached the model and is
close to constant across conditions, which is what licenses recall as the primary metric.}}
\\label{{tab:llm}}
\\small
\\begin{{tabular}}{{lrrr}}
\\toprule
Context given to the model & Recall & Answer acc. & Acc.\\ $\\mid$ present \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # SQuAD replication (only if the run exists)
    sq_path = RES / "squad_stream_results.json"
    if sq_path.exists():
        sq = json.loads(sq_path.read_text())
        SQ_SEL = ["random", "recency", "jaccard", "dense", "oracle"]
        rows = []
        for r in RET:
            cells = " & ".join(pct(sq["matrix"][r][s]["recall"]) for s in SQ_SEL)
            rows.append(f"{RET_LABEL[r]} & {cells} & "
                        f"{pct(sq['matrix'][r]['oracle']['retention_rate'])} " + r"\\")
        head = " & ".join(SEL_LABEL[s] for s in SQ_SEL)
        n = sq["config"]["n_questions"]
        parts["squad"] = (
            "\\begin{table}[t]\n\\centering\n\\caption{The same grid on \\emph{real SQuAD text}: "
            "recall (\\%) of the answer-bearing sentence, " + str(n) + " questions from SQuAD v1.1 dev, "
            "$K{=}5$, $k{=}3$. Each stream mixes the target paragraph's sentences with sentences from "
            "unrelated paragraphs, so nothing marks the distractors. The retention ceiling holds in all "
            "25 cells. Unlike the synthetic benchmark \\textsc{dense} now beats \\textsc{query}, yet "
            "under a bounded buffer it still only reaches the ceiling, never past it.}\n"
            "\\label{tab:squad}\n\\small\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
            "Retention rule & " + head + " & Retention \\\\\n\\midrule\n"
            + chr(10).join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    hdr = "% Generated by neurips_experiments/make_tables.py -- do not edit by hand.\n"
    for name, body in parts.items():
        (OUT.parent / f"tab_{name}.tex").write_text(hdr + body)
    print(f"wrote {len(parts)} table files to {OUT.parent}/tab_*.tex")


if __name__ == "__main__":
    main()
