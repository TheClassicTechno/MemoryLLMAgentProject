"""Timestamp-truncated replay with paired, fixed-order disjoint sensitivity."""
from pathlib import Path
from collections import Counter
import json, sys, hashlib
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'chronology_dec21'))
import replay as rp

def measure(scores,required):
    out={}
    for name,start in [('full',0),('fifo',max(0,len(scores)-50))]:
        store=set(range(start,len(scores)))
        out[name+'_retained']=int(required<=store)
        out[name+'_exposable']=int(required<=store and len(required)<=5)
        dense=set(start+np.flatnonzero(rp.rank(scores[start:])<=5))
        for method,top in [('dense',dense),('recent',set(sorted(store)[-5:]))]:
            tag=name+'_'+method
            out[tag]=int(required<=top)
            out[tag+'_turn']=len(required & top)/len(required)
            assert out[tag]<=out[name+'_exposable']<=out[name+'_retained']
    return out

def summary(rows,bootstrap=False):
    n=len(rows)
    result=dict(n=n,types=dict(Counter(r[3] for r in rows)),multiplicity=dict(Counter(r[4] for r in rows)),
        counts={k:sum(r[2][k] for r in rows) for k in rows[0][2] if not k.endswith('_turn')})
    if bootstrap:
        assert len(set.union(*(r[1] for r in rows)))==sum(len(r[1]) for r in rows)
        index=np.random.default_rng(42).integers(n,size=(10000,n))
    for arm in ['fifo_dense','full_dense']:
        for suffix in ['','_turn']:
            diff=np.array([r[2][arm+suffix]-r[2]['fifo_recent'+suffix] for r in rows])*100
            item=dict(pp=diff.mean())
            if bootstrap:
                item['ci95']=np.percentile(diff[index].mean(axis=1),[2.5,97.5]).tolist()
            result[arm+suffix]=item
    return result

def run():
    folder=root/'data/longmemeval'
    raw=(folder/'longmemeval_s_cleaned.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==rp.SOURCE
    source=[x for x in json.loads(raw) if not x['question_id'].endswith('_abs')]
    prepared=[rp.prepare(x) for x in source]
    lookup={s:i for i,s in enumerate(sorted({x['question'] for x in source}|{t for p in prepared for t in p[0]}))}
    with np.load(folder/'mpnet_embeddings.npz',allow_pickle=False) as cache:
        vec=cache['vectors']
    assert len(lookup)==len(vec) and np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-5)
    rows=[]
    for x,(text,required,end,hashes) in zip(source,prepared):
        scores=np.einsum('ij,j->i',vec[[lookup[t] for t in text[:end]]],vec[lookup[x['question']]],dtype=np.float64)
        rows.append((x['question_id'],hashes,measure(scores,required),x['question_type'],len(required),max(required)<end,end==len(text)))
    prior=json.loads((root/'chronology_dec21/results.json').read_text())
    out={}
    for name,group in [('truncated',rows),('available',[r for r in rows if r[5]]),('clean',[r for r in rows if r[6]])]:
        selected=rp.choose(group,'')
        for label,cohort,boot in [(name,group,False),('disjoint_'+name,selected,True)]:
            out[label]=summary(cohort,boot)
            if label in prior:
                assert prior[label]['n']==len(cohort)
                for k,v in out[label]['counts'].items():
                    if not k.endswith('_exposable'):
                        assert prior[label]['hits'][k]==v
            out[label+'_cap_feasible']=summary([r for r in cohort if r[4]<=5],boot)
        samples=[summary(rp.choose(group,str(i)+'/')) for i in range(100)]
        out[name+'_ranges']={k:[min(s[k]['pp'] for s in samples),max(s[k]['pp'] for s in samples)]
                              for k in ['fifo_dense','fifo_dense_turn','full_dense','full_dense_turn']}
    return out

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
