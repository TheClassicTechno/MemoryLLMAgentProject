"""Run only the targeted rewrite. Never call the source script's main routine."""
import json, sys, urllib.request
from pathlib import Path
base=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base/'neurips_experiments'))
import nick_followup as src
output=Path(__file__).with_name('city.jsonl')
original=src.rows(base/'results/nick_followup/moves.jsonl')
assert [x['id'] for x in original]==list(range(12))
prompt=src.WRITER+' When a fact changes, preserve both the former and current values with their time roles. Do not invent exact dates.'
digest='c97eb11d70b1acdc88af01eef566c1fe4f7fbe93eb1afc06871132f293ff425a'
if '--run' in sys.argv:
    with urllib.request.urlopen('http://localhost:11434/api/tags',timeout=10) as f:
        assert any(x['name']==src.MODEL and x['digest']==digest for x in json.load(f)['models'])
    done={x['id'] for x in src.rows(output)}
    for r in original:
        if r['id'] in done:
            continue
        raw=src.generate(prompt, f"Previous note: {r['previous']}\nNew session: {r['second']}")
        note=' '.join(raw.split()[:35])
        answers=[src.generate(src.READER,f'Notes: {note}\nQuestion: {q}') for q in r['questions']]
        src.append(output,dict(id=r['id'],note=note,answers=answers,raw=raw,prompt=prompt,digest=digest))
        print('completed',r['id'],flush=True)
new=src.rows(output)
assert [x['id'] for x in new]==list(range(12))
for group in [original,new]:
    scores=[]
    for r,x in zip(original,group):
        assert len(x['note'].split())<=35
        now,old=[src.norm(a)==src.norm(b) for a,b in zip(x['answers'],[r['new'],r['old']])]
        both=all(src.norm(r[k]) in src.norm(x['note']).split() for k in ['old','new'])
        scores.append((now,old,now and old,both))
    print('current, former, both answers, both names',list(map(sum,zip(*scores))))
