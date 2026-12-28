"""Verify blank sheets against their private assignments without displaying data."""
from paired import out,root,l
import csv,json
from collections import Counter
def read(file):
    return list(csv.DictReader(file.open(newline='')))
for kind,n in [('reader',160),('bounded',160),('legacy',20)]:
    a,b=[out/('reviewer_'+i)/(kind+'.csv') for i in 'AB']
    src=root/'data/matched26/review.csv' if kind=='bounded' else out/(kind+'.csv')
    assert a.read_bytes()==b.read_bytes()==src.read_bytes()
    rows=read(src)
    assert len(rows)==n and not any(r.get('sufficient') or r.get('label') for r in rows)
    if kind=='bounded':
        keys=json.loads((root/'data/matched26/PRIVATE_key.json').read_text())
        assert len(keys)==len(rows)
        assert Counter(v[2] for v in keys.values())=={'raw':80,'derived':80}
        assert set(Counter(tuple(v[:2]) for v in keys.values()).values())=={2}
    if kind=='reader':
        keys=json.loads((out/'reader_key.json').read_text())['items']
        assert len(keys)==len(rows)
        assert set(Counter(v[0] for v in keys).values())=={16}
        assert Counter(v[2] for v in keys)=={'dense':80,'recency':80}
        assert set(Counter(tuple(v[:2]) for v in keys).values())=={2}
    if kind=='legacy':
        labels=l.judge_index(root/'data/task4_pending/judge_dec25.jsonl')
        mapping=json.loads((out/'legacy_key.json').read_text())
        assert [l.triple_key(r['question'],r['gold_answer'],r['generated_answer']) for r in rows]==mapping['keys']
        assert sorted(i for i,k in enumerate(mapping['keys']) if k not in labels)==sorted(mapping['unresolved'])
        assert len(mapping['unresolved'])==2
    print(kind,n,'blank, paired copies verified')
