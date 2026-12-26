"""Verify the frozen split, accuracy rows and oracle-selection retention."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
learned=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(learned/'neurips_experiments'))
import longmemeval_split as split
import locomo_stream_study as ls

folder=learned/'results/learned'
def read(name):
    return json.loads((folder/(name+'.json')).read_text())

saved=read('longmemeval_split')
qs=split.L.build(split.L.load())
parts=split.stratified_split(qs)
assert all(saved[k]==v for k,v in parts.items())
assert len(set(sum(parts.values(),[])))==len(qs)==470
clean,strict=split.leakage_subsets(qs,parts)
assert (clean,strict)==(saved['test_clean'],saved['test_strict'])
rows=[json.loads(line) for line in (folder/'answer_accuracy_records.jsonl').read_text().splitlines()]
acc=read('answer_accuracy')['populations']
expected={(qid,c) for qid in saved['test'] for c in acc['test_all']['conditions']}
assert len(expected)==len(rows)==470 and expected=={(r['qid'],r['condition']) for r in rows}
assert all(r['clean']==(r['qid'] in clean) for r in rows)
for cohort,summary in acc.items():
    for c,stats in summary['conditions'].items():
        subset=[r for r in rows if r['condition']==c and (cohort=='test_all' or r['clean'])]
        assert len(subset)==summary['n']
        for k,field in [('accuracy','correct_primary'),('accuracy_secondary_judge','correct_secondary'),('dense_recall_all_evidence','all_evidence_in_top5')]:
            assert np.isclose(stats[k],np.mean([r[field] for r in subset]))
test=read('learned_retention_test')
assert test['selected_rule_by_validation']=='L1' and not any(test['sanity'].values())
convs,_=ls.build(json.loads(ls.DATA.read_text()))
counts=[]
for c in convs:
    hits=Counter(q['evidence'] for q in c['qs'])
    ids=[next(iter(t.cites)) for t in c['turns']]
    assert len(ids)==len(set(ids)) and set(hits)<=set(ids)
    n=len(c['qs'])
    counts.append([n,n*min(1,50/len(ids)),sum(v for _,v in hits.most_common(50))])
x=np.array(counts)
def rates(x):
    total,res,oracle=x.sum(axis=0)
    return np.array([res,oracle,oracle-res])/total
rng=np.random.default_rng(42)
draws=[rates(x[rng.integers(len(x),size=len(x))]) for _ in range(10000)]
res,oracle,gap=rates(x)
published=json.loads((root/'results/extensions/future_oracle_results.json').read_text())['locomo']['50']
assert np.isclose(oracle,published['future_oracle']['retention'])
transfer=test['locomo']['primary_user_prefix']['L1']['50']
assert np.isclose(oracle,transfer['future_oracle_retention'])
print(json.dumps(dict(split={k:len(saved[k]) for k in [*parts,'test_clean','test_strict']},
    learned={k:test['longmemeval']['L1'][k]['50'] for k in ['test_all','test_clean','test_strict']},
    qa=acc,locomo=dict(n=int(x[:,0].sum()),reservoir=res,oracle=oracle,gap=gap,
    intervals=dict(zip(['reservoir','oracle','gap'],np.percentile(draws,[2.5,97.5],axis=0).T.tolist())),
    transfer=transfer,oracle_minus_transfer=oracle-transfer['retention'])),indent=2))
