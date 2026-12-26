"""Run locally. Only the summary is suitable for sharing without dataset text."""
from pathlib import Path
import hashlib, json, random, sys
import numpy as np
from tokenizers import Tokenizer
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'neurips_experiments'))
from locomo_stream_study import build

def run(path, packet=None):
    tok=Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    def size(items):
        return len(tok.encode('\n'.join(x.content for x in items),add_special_tokens=False).ids)
    source=(root/'data/locomo/locomo10.json').read_bytes()
    data=json.loads(source)
    convs,dropped=build(data)
    trace=[]
    sample=[]
    rng=random.Random(260126)
    for c,x in zip(convs,data):
        raw=c['turns'][-50:]
        cap=size(raw)
        obs=[]
        for item in reversed(c['obs']):
            if size([item]+obs)>cap:
                break
            obs.insert(0,item)
        assert size(obs)<=cap and len(obs)<len(c['obs'])
        rejected=size(c['obs'][-len(obs)-1:])
        assert rejected>cap
        # Pair each benchmark question with its original reference in source order.
        ids=set.union(*(t.cites for t in c['turns']))
        qs=[q for q in x['qa'] if q.get('category')!=5 and len(q.get('evidence',[]))==1 and q['evidence'][0] in ids]
        assert [q['question'] for q in qs]==[q['question'] for q in c['qs']]
        def hits(buf):
            return sum(any(q['evidence'][0] in t.cites for t in buf) for q in qs)
        trace.append(dict(cid=c['cid'],n=len(qs),cap=cap,used=size(obs),next_total=rejected,
                          kept=len(obs),omitted=len(c['obs'])-len(obs),raw=hits(raw),derived=hits(obs)))
        for i in rng.sample(range(len(qs)),8):
            q=qs[i]
            for arm,buf in [('raw',raw),('derived',obs)]:
                sample.append((c['cid'],i,arm,dict(question=q['question'],reference=q['answer'],
                    context='\n'.join(t.content for t in buf),sufficient='',reason='')))
    a=np.array([[x[k] for k in ('n','raw','derived')] for x in trace])
    n,r,o=map(int,a.sum(axis=0))
    assert n==1122 and len(sample)==160
    b=np.random.default_rng(42).choice(len(a),(10000,len(a)))
    den,u,v=a[b].sum(axis=1).T
    if packet:
        packet.mkdir(mode=0o700,parents=True,exist_ok=False)
        rng.shuffle(sample)
        key={}
        with (packet/'review.jsonl').open('w') as f:
            for j,(cid,i,arm,row) in enumerate(sample):
                key[str(j)]=[cid,i,arm]
                print(json.dumps(dict(id=j,**row)),file=f)
        (packet/'PRIVATE_key.json').write_text(json.dumps(key))
    return dict(tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256(source).hexdigest(),n=n,raw=r,derived=o,
                gain_pp=100*(o-r)/n,ci95=np.percentile(100*(v-u)/den,[2.5,97.5]).tolist(),trace=trace)

if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
