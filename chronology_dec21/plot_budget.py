"""Regenerate the paper's paired storage curves from the aggregate replay."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = json.loads((here / 'budget.json').read_text())
rows = list(data['budgets'].values())
mpl.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .6})
fig, ax = plt.subplots(figsize=(3.28, 2.55))
x = [r['turns'] / data['n'] for r in rows]
for key, label, color, style, marker in [
    ('held', 'Retained', '#626262', ':', ''),
    ('bm25_10', 'BM25, 10', '#a5420c', '-', 's'),
    ('bm25', 'BM25, 5', '#a5420c', '--', 's'),
    ('dense10', 'Dense, 10', '#005488', '-', 'o'),
    ('dense', 'Dense, 5', '#005488', '--', 'o'),
]:
    y = np.array([r[key] for r in rows]) * 100 / data['n']
    ax.plot(x, y, style, label=label, color=color, marker=marker, markersize=3,
            markerfacecolor='white' if style == '--' else color, linewidth=1.3)
ax.set(xlabel='Mean number of turns stored', ylabel='Complete evidence sets (%)',
       xlim=(-4, 475), ylim=(-2, 100), xticks=range(0, 401, 100))
ax.grid(axis='y', linewidth=.4, color='.87')
ax.set_axisbelow(True)
ax.legend(loc='upper left', frameon=False, fontsize=7.4, labelspacing=.25)
fig.tight_layout(pad=.35)
fig.savefig(here.parent / 'NAACL/submission/fig_budget.pdf', metadata={'CreationDate': None})
