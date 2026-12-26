"""Prepare private context for reference authors without any generated answers."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'neurips_experiments'))
import longmemeval_dates_run as r
import longmemeval_dates_score as s
folder=r.PRIVATE/'drafts'
key=json.loads((folder/'answer_key.json').read_text())
assert r.sha256(r.DATASET)==r.load_config()['dataset_sha256']
rows=[]
for x in json.loads(r.DATASET.read_text()):
    q=x['question_id']
    if q not in key:
        continue
    entry=key[q]
    assert entry['question']==x['question'] and entry['reference']==str(x['answer'])
    for sid in x['answer_session_ids']:
        i=x['haystack_session_ids'].index(sid)
        stamp=x['haystack_dates'][i]
        turns=x['haystack_sessions'][i]
        evidence=[t['content'] for t in turns if t.get('has_answer')]
        rows.append(dict(question_id=q,question=x['question'],question_date=x['question_date'],
            reference_answer=entry['reference'],key_issue=s.entry_problem(entry) or 'review draft',
            support_session=sid,session_date=stamp,after_question=int(r.timestamp(stamp)>r.timestamp(x['question_date'])),
            labeled_turns='\n'.join(evidence),session='\n'.join(t['role']+': '+t['content'] for t in turns),
            event='',correct_date='',comment=''))
assert set(key)=={x['question_id'] for x in rows} and len(key)==118
assert len({x['question_id'] for x in rows if x['after_question']})==40
assert max(len(str(v)) for x in rows for v in x.values())<32767
with (folder/'source_review.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows),'question-session rows')
