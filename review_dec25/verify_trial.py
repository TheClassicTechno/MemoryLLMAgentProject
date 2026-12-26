"""Offline pilot audit without scoring or publishing private responses."""
from pathlib import Path
import sys, json
from collections import Counter
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'neurips_experiments'))
import longmemeval_dates_run as r

def read(name):
    return [json.loads(x) for x in (r.PRIVATE/'trial'/name).read_text().splitlines()]

cfg=r.load_config()
protocol=json.loads((r.PUBLIC/'trial/protocol.json').read_text())
assert protocol['model_digest']==cfg['model_digest']
assert protocol['prompt_sha256']==cfg['prompt_sha256']==r.prompt_fingerprints(cfg)
assert r.sha256(r.DATASET)==protocol['dataset_sha256']
data=json.loads(r.DATASET.read_text())
trial=r.cases(data,cfg,'trial')
full=r.cases(data,cfg,'full')
assert len(trial)==9 and {c['id'] for c in trial}==set(cfg['excluded_ids'])
assert len(full)==118 and not set(cfg['excluded_ids']) & {c['id'] for c in full}
assert sum(c['later_support'] for c in full)==40
assert len({c['group'] for c in full})==101
notes,answers=read('notes.jsonl'),read('answers.jsonl')
lookup={(x['sid'],x['kind']):x for x in notes}
assert len(lookup)==len(notes)
assert set(lookup)=={(s['sid'],k) for c in trial for s in c['sessions'] for k in ['plain','dated']}
assert all(n['failure'] or n['note']==' '.join(n['raw'].split()[:35]) for n in notes)
assert len(answers)==27
assert {(a['id'],a['version']) for a in answers}=={(c['id'],v) for c in trial for v in r.VERSIONS}
for a in answers:
    c=next(c for c in trial if c['id']==a['id'])
    sessions=r.note_order(c['id'],c['sessions'])
    assert a['session_order']==[s['sid'] for s in sessions]
    v=a['version']
    pairs=[(lookup[s['sid'],'dated' if v=='note_written' else 'plain']['note'],s['day']) for s in sessions]
    if a['failure']!='note failed':
        assert a['notes_shown']==r.reader_notes(v,pairs,cfg)
    assert a['failure'] or a['answer'].strip()
print(json.dumps(dict(questions=len(trial),notes=len(notes),answers=len(answers),
    failed_notes=sum(bool(n['failure']) for n in notes),failed_answers=sum(bool(a['failure']) for a in answers),
    cut=dict(Counter(n['kind'] for n in notes if n['cut'])),limit=dict(Counter(n['kind'] for n in notes if n['hit_limit'])),
    protocol_sha256=r.sha256(r.PUBLIC/'trial/protocol.json'),raw_sha256={name:r.sha256(r.PRIVATE/'trial'/name) for name in ['notes.jsonl','answers.jsonl']}),indent=2))
