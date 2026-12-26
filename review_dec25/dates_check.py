"""Read-only data and scoring review for Nick's date branch."""
import sys,json
from pathlib import Path
from datetime import datetime
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'neurips_experiments'))
import longmemeval_dates_run as run
import longmemeval_dates_score as score
cfg=run.load_config()
assert run.sha256(run.DATASET)==cfg['dataset_sha256']
data=json.loads(run.DATASET.read_text())
cases=run.cases(data,cfg,'full')
def stamp(t):
    return datetime.strptime(t,'%Y/%m/%d (%a) %H:%M')
by_id={x['question_id']:x for x in data}
later=[]
for c in cases:
    x=by_id[c['id']]
    dates=dict(zip(x['haystack_session_ids'],x['haystack_dates']))
    if any(stamp(dates[s])>stamp(x['question_date']) for s in x['answer_session_ids']):
        later.append(c['id'])
print(json.dumps(dict(n=len(cases),same_day=sum(c['same_day'] for c in cases),
    groups=len({c['group'] for c in cases}),later=len(later),remaining=len(cases)-len(later),
    later_ids=sorted(later),scoring_probes={a:score.decide(a,dict(kind='count',accepts=[[14,'day']]))
    for a in ['14 days','two weeks','14 seconds','14 business weeks']}),indent=2))
