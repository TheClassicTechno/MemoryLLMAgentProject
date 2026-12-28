"""Run only on independently completed private reviewer copies. No automatic adjudication."""
from pathlib import Path
import csv,json,os,sys
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/'data/paired27'
def records(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def scores(src,dst,kind):
    field,note,idcol,allowed=('sufficient','reason','id',{'1':1,'0':0}) if kind=='bounded' else ('label','note','item',{'CORRECT':1,'WRONG':0})
    original=records(src);saved=records(dst)
    template={r[idcol]:r for r in original}
    if not original or len(original)!=len(saved) or len(template)!=len(original): raise ValueError('Wrong number of records')
    out={}
    for row in saved:
        k=row[idcol]
        if k in out or k not in template or set(row)!=set(template[k]):raise ValueError('Invalid row IDs or columns')
        if any(row[c]!=template[k][c] for c in row if c not in [field,note]):raise ValueError('Changed input text at '+k)
        label=row[field].strip().upper()
        if label not in allowed or (kind=='bounded' and not row[note].strip()):raise ValueError(f'Missing label or reason at {dst.name} row {k}')
        out[k]=allowed[label]
    return out
def compare(a,b):
    if a.keys()!=b.keys() or not a:raise ValueError('Unpaired labels')
    dif=[k for k in a if a[k]!=b[k]]
    pa=sum(a.values())/len(a);pb=sum(b.values())/len(b)
    obs=1-len(dif)/len(a);exp=pa*pb+(1-pa)*(1-pb)
    return dict(n=len(a),agreement=obs,kappa=(obs-exp)/(1-exp) if exp<1 else None,
                disagreements=dif,positive_counts=[sum(a.values()),sum(b.values())])
def paired(kind,labels):
    if kind=='bounded':
        items=json.loads((root/'data/matched26/PRIVATE_key.json').read_text())
        a,b='derived','raw'
    else:
        key=json.loads((folder/'reader_key.json').read_text())
        items={str(i):r for i,r in enumerate(key['items'])}
        a,b='dense','recency'
    sizes=[x['n'] for x in json.loads((root/'review_dec25/token_audit.json').read_text())['trace']]
    assert sum(sizes)==1122
    pop=sizes if kind=='bounded' else key['population']
    assert labels.keys()==items.keys()
    grouped=defaultdict(dict)
    for k,(cid,q,arm) in items.items():
        assert arm not in grouped[cid,q]
        grouped[cid,q][arm]=labels[k]
    nums=[]
    for i in range(10):
        rows=[g for (j,_),g in grouped.items() if j==i]
        assert len(rows)==min(8,pop[i]) and all(set(g)=={a,b} for g in rows)
        nums.append(pop[i]*sum(g[a]-g[b] for g in rows)/max(1,len(rows)))
    draws=np.random.default_rng(42).integers(0,10,(10000,10))
    boot=100*np.array(nums)[draws].sum(1)/np.array(sizes)[draws].sum(1)
    return dict(comparison=a+' minus '+b,delta_pp=100*sum(nums)/1122,
                per_conversation_pp=[100*x/n for x,n in zip(nums,sizes)],
                cluster_ci95_pp=np.percentile(boot,[2.5,97.5]).tolist())
def main(kind):
    assert kind in ('bounded','reader','legacy')
    src=root/'data/matched26/review.csv' if kind=='bounded' else folder/(kind+'.csv')
    a,b=[scores(src,folder/('reviewer_'+r)/(kind+'.csv'),kind) for r in 'AB']
    result=compare(a,b)
    if kind=='legacy':
        missing=json.loads((folder/'legacy_key.json').read_text())['unresolved']
        result['separate_human_decisions']={k:[a[str(k)],b[str(k)]] for k in missing}
    else:
        result['by_reviewer']=[paired(kind,x) for x in (a,b)]
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    main(sys.argv[1])
