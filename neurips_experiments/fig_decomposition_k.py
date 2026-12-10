"""Figure: access and query-awareness terms of the mixed comparison versus buffer size K,
on LoCoMo and LongMemEval (attribution order of Eq. 2 in the paper).

Reads only committed result files and writes:
  NAACL/submission/fig_decomp_k.pdf               (the figure; TrueType fonts, fonttype 42)
  results/extensions/fig_decomp_k_values.json     (every plotted value and interval, for checking)

Fields used:
  LoCoMo      results/naacl/locomo_stream_results.json
              contrasts[K].access_keepall_dense_vs_recency_dense
              contrasts[K].query_awareness_recency_dense_vs_recency_recency
  LongMemEval results/extensions/longmemeval_stream_results.json
              contrasts[K].all.paper_order.{access, query_awareness}
Intervals are the 95% bootstrap intervals stored in those files (LoCoMo: over
conversations; LongMemEval: over questions).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "NAACL" / "submission" / "fig_decomp_k.pdf"
OUT_JSON = ROOT / "results" / "extensions" / "fig_decomp_k_values.json"

# Same palette family and ink as neurips_experiments/figures.py (Okabe-Ito); the pair
# #0072B2 / #D55E00 passes the dataviz validator (CVD dE 21.9 protan, normal dE 31.2).
ACCESS, QUERY = "#0072B2", "#D55E00"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#dcdcdc"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix",
})
KS = ["25", "50", "100", "200"]


def pp(c):
    return {"diff": 100 * c["diff"], "lo": 100 * c["ci95"][0], "hi": 100 * c["ci95"][1]}


def load():
    loc = json.loads((ROOT / "results/naacl/locomo_stream_results.json").read_text())["contrasts"]
    lme = json.loads((ROOT / "results/extensions/longmemeval_stream_results.json").read_text())["contrasts"]
    vals = {"LoCoMo": {}, "LongMemEval": {}}
    for k in KS:
        vals["LoCoMo"][k] = {
            "access": pp(loc[k]["access_keepall_dense_vs_recency_dense"]),
            "query_awareness": pp(loc[k]["query_awareness_recency_dense_vs_recency_recency"]),
        }
        po = lme[k]["all"]["paper_order"]
        vals["LongMemEval"][k] = {"access": pp(po["access"]), "query_awareness": pp(po["query_awareness"])}
    return vals


def main():
    vals = load()
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.28), sharey=True)
    x = list(range(len(KS)))
    for ax, name in zip(axes, ["LoCoMo", "LongMemEval"]):
        for term, col, mk, lab in [("access", ACCESS, "o", "access"),
                                   ("query_awareness", QUERY, "s", "query awareness")]:
            d = [vals[name][k][term] for k in KS]
            y = [v["diff"] for v in d]
            ax.fill_between(x, [v["lo"] for v in d], [v["hi"] for v in d], color=col, alpha=0.18,
                            linewidth=0)
            ax.plot(x, y, color=col, marker=mk, markersize=3.2, linewidth=1.2)
            if name == "LoCoMo":  # direct labels where the two lines are far apart; no legend
                xi = 1 if term == "access" else 0
                ax.annotate(lab, (x[xi], y[xi]), xytext=(2, 7), textcoords="offset points",
                            va="bottom", ha="left", fontsize=6.5, color=INK)
        ax.set_title(name, color=INK)
        ax.set_xticks(x, KS)
        ax.set_xlabel("buffer size $K$ (turns)")
        ax.set_ylim(0, 60)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("pp of evidence recall")
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.29, top=0.86, wspace=0.12)
    fig.savefig(OUT_PDF)
    OUT_JSON.write_text(json.dumps({"source": __doc__.strip().splitlines()[0], "values_pp": vals},
                                   indent=1))
    print("wrote", OUT_PDF, OUT_JSON)
    for name in vals:
        for k in KS:
            a, q = vals[name][k]["access"], vals[name][k]["query_awareness"]
            print(f"{name:12s} K={k:>3s} access {a['diff']:+.1f} [{a['lo']:+.1f},{a['hi']:+.1f}]"
                  f"  query {q['diff']:+.1f} [{q['lo']:+.1f},{q['hi']:+.1f}]")


if __name__ == "__main__":
    main()
