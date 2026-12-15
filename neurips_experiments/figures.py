"""Main figure for the paper. Reads only results/neurips/study_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "neurips" / "study_results.json"
OUT = ROOT / "results" / "neurips" / "fig_main.pdf"

# Fixed categorical order, assigned to the entity (retention rule), never to rank
# and never cycled. Validated: CVD dE 11.0, normal-vision dE 21.1, light surface.
# Distinct markers provide secondary encoding, which the low-contrast slots require.
ORDER = ["keep_all", "type_oracle", "frequency", "recency", "random"]
COLOR = {
    "keep_all": "#0072B2",
    "type_oracle": "#D55E00",
    "frequency": "#009E73",
    "recency": "#E69F00",
    "random": "#CC79A7",
}
MARKER = {"keep_all": "o", "type_oracle": "s", "frequency": "^", "recency": "D", "random": "v"}
LABEL = {
    "keep_all": "unbounded",
    "type_oracle": "type-oracle",
    "frequency": "frequency",
    "recency": "recency",
    "random": "random",
}

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#dcdcdc"

plt.rcParams.update({
    "font.size": 7,
    "font.family": "serif",
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.dpi": 200,
    "pdf.fonttype": 42,  # TrueType, not Type 3 (venue PDF checks)
    "ps.fonttype": 42,
})


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 105)


def main() -> None:
    d = json.loads(RESULTS.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75))

    # -- (a) recall vs memory budget, query-aware selection ------------------
    ax = axes[0]
    ks = [2, 3, 5, 10, 20]
    for ret in ORDER:
        ys = [d["budget_sweep"][str(k)][ret]["jaccard"]["recall"] * 100 for k in ks]
        ax.plot(range(len(ks)), ys, color=COLOR[ret], marker=MARKER[ret], markersize=3.2,
                linewidth=1.2, label=LABEL[ret], clip_on=False)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("memory budget $K$")
    ax.set_ylabel("required-fact recall (%)")
    ax.set_title("(a) Budget", loc="left")
    style(ax)

    # -- (b) recall vs delay -------------------------------------------------
    ax = axes[1]
    buckets = ["0-2", "3-5", "6-9"]
    for ret in ORDER:
        v = d["delay_analysis"][ret]["jaccard"]
        ys = [v[b]["recall"] * 100 for b in buckets]
        ax.plot(range(len(buckets)), ys, color=COLOR[ret], marker=MARKER[ret], markersize=3.2,
                linewidth=1.2, label=LABEL[ret], clip_on=False)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets)
    ax.set_xlabel("facts observed after target")
    ax.set_title("(b) Delay", loc="left")
    style(ax)

    # -- (c) decomposition of the apparent query-awareness advantage ---------
    ax = axes[2]
    m = d["retention_selection_matrix"]["informative"]
    base = m["recency"]["recency"]["recall"] * 100          # bounded, query-independent
    mid = m["recency"]["jaccard"]["recall"] * 100           # + query-aware selection
    top = m["keep_all"]["jaccard"]["recall"] * 100          # + unbounded access
    vals = [base, mid, top]
    names = ["recency ret.\nrecency sel.", "recency ret.\nquery sel.", "unbounded\nquery sel."]
    cols = [COLOR["recency"], COLOR["frequency"], COLOR["keep_all"]]
    bars = ax.bar(range(3), vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center",
                fontsize=6.5, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=5.6)
    ax.set_title("(c) Decomposition", loc="left")
    style(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=5,
               handlelength=1.5, columnspacing=1.3, handletextpad=0.4,
               bbox_to_anchor=(0.5, -0.19))
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=220)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
