"""Score complete records only and make the masked paired response sample."""
import os,csv,json,random,sys
from collections import Counter,defaultdict
from paired import out,l,freeze,arms,digest,root,model
import numpy as np
from pathlib import Path
os.umask(0o077)
def make_packet(pairs):
    rng=random.Random(2713)
    sample=[]
    total=[]
    for cid in range(10):
        eligible=[k for k,g in pairs.items() if k[0]==cid and g['recency']['prediction']!=g['dense']['prediction']]
        total.append(len(eligible))
        for k in rng.sample(eligible,min(8,len(eligible))):
            for a in ('recency','dense'):
                sample.append((k,a,pairs[k][a]))
    rng.shuffle(sample)
    freeze(out/'reader_key.json',dict(population=total,items=[[k[0],k[1],a] for k,a,_ in sample]))
    target=out/'reader.csv'
    rows=[[str(i),r['question'],str(r['gold']),r['prediction'],'',''] for i,(_,_,r) in enumerate(sample)]
    if not target.exists():
        with target.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(['item','question','gold_answer','generated_answer','label','note'])
            w.writerows(rows)
    assert list(csv.reader(target.open(newline='')))[1:]==rows
    return {'different':total,'sample_pairs':len(rows)//2}

def analyze():
    convs,_=l.load_convs()
    design=json.loads((out/'design.json').read_text())
    cfg=json.loads((out/'settings.json').read_text())
    assert cfg['dataset']==digest(l.DATA.read_bytes())
    assert cfg['plan']==digest(Path(__file__).with_name('paired_protocol.md').read_bytes())
    replies=l.load_jsonl(out/'responses.jsonl')
    response={x['key']:x for x in replies}
    assert len(response)==len(replies) and set(response)=={x['key'] for x in design},'Incomplete or duplicate responses'
    assert all(0<x['tokens']<=1952 for x in replies)
    pairs=defaultdict(dict)
    for row in design:
        cid,i,a=row['cid'],row['qi'],row['arm']
        c=convs[cid];q=c['qs'][i];g=c['golds'][i]
        turns=c['turns'] if a=='support' else c['turns'][-50:]
        ts=[t for t in turns if t.cites.intersection(row['ids'])]
        assert [next(iter(t.cites)) for t in ts]==row['ids']
        assert len(ts)==(1 if a=='support' else 5)
        assert row['hit']==int(q['evidence'] in row['ids'])
        prompt=l.make_prompt(q['question'],ts,c['dates'])
        assert digest(l.request_body(model,prompt))==row['key']
        rep=response[row['key']]
        p=rep['pred']
        assert a not in pairs[cid,i]
        pairs[cid,i][a]=dict(question=q['question'],gold=g,prediction=p,
            f1=l.locomo_f1(p,g,q['category']),exact=int(bool(l.normalize_answer(p)) and l.normalize_answer(p)==l.normalize_answer(str(g))),
            hit=row['hit'],tokens=rep['tokens'])
    assert len(pairs)==1122 and all(set(x)==set(arms) for x in pairs.values())
    stats={'sample':make_packet(pairs),'sources':dict(Counter(r['source'] for r in replies)),
           'fresh_done':dict(Counter(r['reason'] for r in replies if r['source']=='fresh')),'metrics':{}}
    counts=[]
    for a in arms:
        toks=[g[a]['tokens'] for g in pairs.values()]
        stats['metrics'][a]=dict(min_tokens=min(toks),max_tokens=max(toks),median_tokens=float(np.median(toks)))
        for field in ('hit','f1','exact'):
            def values(arm):
                return {j:[g[arm][field] for k,g in pairs.items() if k[0]==j] for j in range(10)}
            v=values(a)
            result=dict(mean=sum(map(sum,v.values()))/1122)
            if a!='recency':result.update(l.paired_contrast(v,values('recency')))
            stats['metrics'][a][field]=result
            for j,nums in v.items():counts.append([a,field,j,len(nums),sum(nums)])
    base=Path(__file__).resolve().parent
    freeze(base/'reader_totals.json',counts)
    freeze(base/'reader_results.json',stats)
    print(json.dumps(stats,indent=1))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    analyze()
