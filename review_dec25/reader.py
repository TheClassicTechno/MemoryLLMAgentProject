"""Offline audit. No external calls and no imputation of official verdicts."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np

root = Path(__file__).resolve().parents[1]
task = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(task/'neurips_experiments'))
import locomo_reader_study as s

p = s.paths(task/'results/naacl', 'qwen3.5:9b')
judged = s.judge_index(p['judge'])
for x in s.load_jsonl(p['judge']):
    if x['ok']:
        assert x['label'] in ('CORRECT','WRONG') and x['label']==judged[x['key']]['label']
rows = s.score_records(s.load_jsonl(p['records']), judged)
arms = {c:{} for c in s.CONDITIONS}
questions = {}
needed = set()
for r in rows:
    k = r['cid'],r['q_index']
    pair = r['question'],r['gold'],r['evidence']
    assert questions.setdefault(k,pair)==pair
    a = arms[r['condition']]
    assert k not in a
    a[k] = r
    if r['prediction']:
        needed.add(s.triple_key(*pair[:2],r['prediction']))
assert len(questions)==1122 and all(set(a)==set(questions) for a in arms.values())
assert len(set(k[0] for k in questions))==10
out = dict(n=len(rows), unique=len(needed), missing=len(needed-judged.keys()),
           fallback=sum(bool(judged[k].get('fallback')) for k in needed & judged.keys()),
           gates=json.loads(p['run'].read_text())['gates'], conditions={}, contrasts={})
for name,a in arms.items():
    stats = {}
    for flag in [None,1,0]:
        group = [r for r in a.values() if flag is None or r['evidence_present']==flag]
        labels = [r['judge'] for r in group if r['judge'] is not None]
        stats[{None:'all',1:'present',0:'absent'}[flag]]=dict(
            n=len(group),judged=len(labels),correct=sum(labels),
            accuracy=np.mean(labels) if labels else None)
    stats['fallback_rows']=sum(bool(judged.get(s.triple_key(r['question'],r['gold'],r['prediction']),{}).get('fallback')) for r in a.values())
    out['conditions'][name]=stats
for name,(a,b) in s.CONTRASTS.items():
    out['contrasts'][name]={}
    for field in ['judge','f1','evidence_present']:
        left,right={},{}
        lo=hi=0
        for k in sorted(questions):
            x,y = arms[a][k][field],arms[b][k][field]
            lo+=(0 if x is None else x)-(1 if y is None else y)
            hi+=(1 if x is None else x)-(0 if y is None else y)
            if None not in (x,y):
                left.setdefault(k[0],[]).append(x)
                right.setdefault(k[0],[]).append(y)
        out['contrasts'][name][field]=dict(s.paired_contrast(left,right),
            n=sum(map(len,left.values())), all_row_bounds=[lo/1122,hi/1122])
print(json.dumps(out,indent=2))
