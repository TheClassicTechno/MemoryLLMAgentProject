"""Read-only checks of draft or finished key and sheet. Never sets approval."""
import csv,json,sys,html,os,hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'neurips_experiments'))
import longmemeval_dates_run as r, longmemeval_dates_score as s
os.umask(0o077)
out=root/'data/paired27'
out.mkdir(exist_ok=True,parents=True)
cfg=r.load_config()
assert r.sha256(r.DATASET)==cfg['dataset_sha256']
assert cfg['prompt_sha256']==r.prompt_fingerprints(cfg)
assert r.sha256(r.nick_followup.__file__)==cfg['nick_followup_sha256']
raw=json.loads(r.DATASET.read_text())
by={x['question_id']:x for x in raw}
cases=r.cases(raw,cfg,'full')
wants={x['id']:x['type'] for x in cases}
assert len(wants)==len(cases)==118 and not set(wants)&set(cfg['excluded_ids'])
assert len(set(x['group'] for x in cases))==101
fmt='%Y/%m/%d (%a) %H:%M'
def stamp(d):return datetime.strptime(d,fmt)
folder=Path(sys.argv[1]) if len(sys.argv)>1 else r.PRIVATE
kp,sp=folder/'answer_key.json',folder/'reference_sheet.csv'
key=json.loads(kp.read_text()) if kp.exists() else {}
sheet=list(csv.DictReader(sp.open(newline=''))) if sp.exists() else []
issues=r.key_problems(key,wants) if key else ['No key']
issues+=r.sheet_problems(sp,wants) if sheet else ['No sheet']
blanks=0
cohort=[]
esc=html.escape
page=['''<!doctype html><meta charset="utf-8"><title>Date verification · Private</title>
<style>body{font:17px/1.55 system-ui;color:#152938;max-width:860px;margin:40px auto;padding:0 20px}h2{border-top:2px solid #157868;padding-top:14px}summary{cursor:pointer;color:#08665d}details{background:#f3f8fa;padding:14px;margin:12px 0}a{color:#14665d}small{color:#596571}p{white-space:pre-wrap}</style>
<h1>Independent date verification</h1>Private source conversations. Use the blank worksheet to derive each answer before opening the reference. For each event record its session, turn, date, precision and reasoning. Keep event dates separate from message dates. Flag ambiguity and conflicts. This page saves no judgments.<p>''']
page.extend(f'<a href="#q{i}">{i}</a> ' for i in range(1,119))
page.append('</p>')
for i,c in enumerate(cases,1):
    k=c['id']; x=by[k]
    assert x['question']==c['question'] and str(x['answer'])==c['reference']
    draft=s.draft_entry(c,cfg['decisions'])
    blanks+=bool(s.entry_problem(draft))
    if k in key:
        a=key[k]
        if a.get('question')!=x['question'] or str(a.get('reference'))!=c['reference']:issues.append(k+' changed source')
        if not s.entry_problem(a):
            if s.decide(c['reference'],a) is not True:issues.append(k+' inspect reference scoring')
            if a['kind']=='pick' and set(map(s.norm,a['correct']))&set(map(s.norm,a['others'])):issues.append(k+' alias collision')
            if any(s.is_unknown(v) for v in a['variants']):issues.append(k+' unknown accepted')
    for row in sheet:
        if row['question_id']==k and (row['question']!=c['question'] or row['reference_answer']!=c['reference']):issues.append(k+' changed sheet text')
    later=False
    page.append(f'<h2 id="q{i}">{i} · {esc(k)}</h2><b>{esc(c["question"])}</b><p>Asked {esc(x["question_date"])}</p>')
    for sid in x['answer_session_ids']:
        assert x['haystack_session_ids'].count(sid)==1
        ix=x['haystack_session_ids'].index(sid)
        day=x['haystack_dates'][ix]
        later |= stamp(day)>stamp(x['question_date'])
        page.append(f'<details><summary>{esc(sid)} · {esc(day)}</summary>')
        for j,t in enumerate(x['haystack_sessions'][ix],1):
            page.append(f'<p><small>{j} · {esc(t["role"])}</small> {esc(t["content"])}</p>')
        page.append('</details>')
    assert later==c['later_support']
    page.append('<details><summary>Reveal benchmark reference after deriving your answer</summary>'+esc(c['reference'])+'</details>')
    cohort.append([i,k,int(not later),int(k!='f0853d11')])
assert blanks==42 and sum(x[2] for x in cohort)==78 and sum(x[3] for x in cohort)==117
(out/'date_sources.html').write_text(''.join(page))
if not (out/'independent.csv').exists():
    with (out/'independent.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['number','question_id','derived_answer','event','event_date','session_and_turn','reason','uncertainty','key_agrees','sheet_agrees','resolution'])
        for x in cohort:w.writerow(x[:2]+['']*9)
with (out/'cohorts.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['number','id','no_later_support','without_f0853d11']);w.writerows(cohort)
report=dict(n=118,groups=101,no_later_support=78,without_f0853d11=117,draft_incomplete=blanks,
            key_sha256=r.sha256(kp) if kp.exists() else None,sheet_sha256=r.sha256(sp) if sp.exists() else None,
            issues=issues,approved=False)
print(json.dumps(report,indent=2))
