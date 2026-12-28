"""Check the added comparisons against conversation and question records."""
import json
from pathlib import Path
from collections import Counter
from statistics import mean
root=Path(__file__).resolve().parents[1]
def read(p):
    return json.loads((root/p).read_text())
d=read('chronology_dec21/matched.json')
s=(root/'NAACL/submission/chronology.tex').read_text()
r=d['per_question']
assert len(r)==470 and len(d['orders'])==100
assert d['supplied_components']==[470] and d['components']==[468,1,1]
assert d['available_components']==[430] and d['test_shared_train']==94
assert sum(v['available'] for v in r.values())==430
for key,label in zip(['recent','bm25','dense','rrf'],['Recency','BM25','Dense','Fusion']):
    row=[label]
    for store in ('full','fifo'):
        assert all(0<=x[store][key]<=min(5,x[store]['held'])<=x['size'] for x in r.values())
        hits=sum(x[store][key]==x['size'] for x in r.values())
        pct=mean(100*x[store][key]/x['size'] for x in r.values())
        assert hits==d['primary'][store][key]['complete']
        row.extend([str(hits),f'{pct:.2f}'])
    assert ' & '.join(row) in s
for store in ('full','fifo'):
    for method,stats in d['primary'][store].items():
        assert sum(stats['stages'].values())==470
orig=[json.loads(l) for l in (root/'results/extensions/longmemeval_stream_records.jsonl').open()]
orig=[x for x in orig if x['K']==50 and x['retention_rule']=='recency' and x['selection']=='dense']
assert len(orig)==470 and sum(x['ret_all'] and r[x['qid']]['size']<=5 for x in orig)==30
assert sum(x['rec_all'] for x in orig)==20
assert d['fixed']['fifo']['dense']['complete']==5
loc=read('results/naacl/locomo_per_conversation.json')['per_conversation']
assert [sum(round(x[k]*x['n_questions']) for x in loc) for k in ('obs_recall_dense','raw_recall_dense')]==[252,80]
assert round(read('results/naacl/locomo_stream_results_task3.json')['compressed']['50']['dense']['retention']*1122)==293
assert round(100*(252-80)/1122,1)==15.3
assert round(100*(293-101)/1122,1)==17.1
print('Matched counts and means, cohort structure, original feasibility and LoCoMo contrasts agree.')
