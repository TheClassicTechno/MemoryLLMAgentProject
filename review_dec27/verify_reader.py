"""Regenerate manuscript numbers from the chronological follow-up totals."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
m=json.loads((base/'reader_results.json').read_text())
p=(base.parent/'NAACL/submission/main.tex').read_text()
assert sum(m['sample']['different'])==780 and m['sample']['sample_pairs']==80
assert sum(m['sources'].values())==5570 and m['sources']['prior']==1134
assert m['fresh_done']['length']==7 and m['sources']['fresh']==4436
assert max(r['max_tokens'] for r in m['metrics'].values())==465
for arm,x in m['metrics'].items():
    label=dict(recency='Recency',dense='Dense',fusion='Fusion',bm25='BM25',support='Support only')[arm]
    row=f"{label} & {1122*x['hit']['mean']:,.0f} & {x['median_tokens']:.0f} & {100*x['f1']['mean']:.2f} & {100*x['exact']['mean']:.2f}"
    assert row in p,row
for name,metric in [('F1','f1'),('exact-match','exact')]:
    x=m['metrics']['dense'][metric]
    a,b=x['ci95']
    assert f"{100*x['diff']:.2f} {name} points $[{100*a:.2f},{100*b:.2f}]$" in p
print('20 chronological table values and 6 paired estimates/endpoints verified')
