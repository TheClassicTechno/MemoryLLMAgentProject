"""Chronological local reader replay, serial and resumable. Inputs stay in data/."""
from pathlib import Path
import json,random,sys,os,hashlib,time,fcntl
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'neurips_experiments'))
import locomo_reader_study as l
out=root/'data/paired27'
model=l.DEFAULT_MODEL
arms=['recency','bm25','dense','fusion','support']
def digest(b):
    return hashlib.sha256(b).hexdigest()
def freeze(path,value):
    if path.exists():
        assert json.loads(path.read_text())==value,path
    else:
        path.write_text(json.dumps(value))
def reader(old=None):
    os.umask(0o077)
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    convs,_=l.load_convs()
    md=l.model_digest(model,l.ollama_get('/api/tags'))
    l.check_digest(model,md)
    cfg=l.run_config(model,list(range(10)),1122,md,l.ollama_get('/api/version')['version'])
    assert cfg['ollama_version']=='0.40.23' and md=='c97eb11d70b1acdc88af01eef566c1fe4f7fbe93eb1afc06871132f293ff425a'
    freeze(out/'settings.json',dict(request=json.loads(l.request_body(model,'')),digest=md,
           version=cfg['ollama_version'],dataset=digest(l.DATA.read_bytes()),cap=l.MAX_PROMPT_TOKENS,
           plan=digest(Path(__file__).with_name('paired_protocol.md').read_bytes())))
    cache={}
    if old:
        paths=l.paths(Path(old),model)
        assert json.loads(paths['run'].read_text())['config']==cfg
        for x in l.load_jsonl(paths['records']):
            c=convs[x['cid']]
            i=x['q_index']
            assert c['qs'][i]['question']==x['question'] and c['golds'][i]==x['gold']
            cache[x['cid'],i,tuple(x['exposed'])]=x
    emb=out/'emb.npz'
    if not emb.exists():
        l.encode_like_stream_study(convs)
        np.savez(emb,texts=list(l.study._EMB),vectors=list(l.study._EMB.values()))
    with np.load(emb,allow_pickle=False) as z:
        l.study._EMB=dict(zip(z['texts'],z['vectors']))
    rows=[]
    jobs={}
    reuse={}
    for c in convs:
        buf=c['turns'][-50:]
        for i,q in enumerate(c['qs']):
            def order(rule):
                return l.select(rule,buf,q['question'],50,-1,random.Random(l.SELECTION_SEED))
            b,d=order('bm25'),order('dense')
            score={t:1/(61+j) for j,t in enumerate(b)}
            for j,t in enumerate(d):
                score[t]+=1/(61+j)
            f=sorted(buf,key=lambda t:(score[t],t.timestamp),reverse=True)
            support=[t for t in c['turns'] if q['evidence'] in t.cites]
            assert len(support)==1
            for arm,turns in zip(arms,[buf[-5:],b[:5],d[:5],f[:5],support]):
                ts=sorted(turns,key=lambda t:t.timestamp)
                ids=[next(iter(t.cites)) for t in ts]
                prompt=l.make_prompt(q['question'],ts,c['dates'])
                k=digest(l.request_body(model,prompt))
                jobs[k]=prompt
                rows.append(dict(cid=c['cid'],qi=i,arm=arm,key=k,ids=ids,
                                 hit=int(q['evidence'] in ids)))
                saved=cache.get((c['cid'],i,tuple(ids)))
                if saved:
                    reuse[k]=dict(key=k,pred=saved['prediction'],tokens=saved['prompt_tokens'],source='prior')
    assert len(rows)==5610
    hits={a:sum(x['hit'] for x in rows if x['arm']==a) for a in arms}
    assert hits['dense']==80 and hits['support']==1122 and hits['recency']==2,hits
    freeze(out/'design.json',rows)
    path=out/'responses.jsonl'
    done={x['key']:x for x in l.load_jsonl(path)} if path.exists() else {}
    assert set(done)<=jobs.keys()
    pending=sorted(jobs.keys()-done.keys()-reuse.keys())
    random.Random(2712).shuffle(pending)
    print(hits,len(jobs),'unique',len(reuse),'cached',len(pending),'new',flush=True)
    t=time.time()
    with path.open('a') as file:
        for k in sorted(reuse.keys()-done.keys()):
            assert 0<reuse[k]['tokens']<=1952
            print(json.dumps(reuse[k]),file=file,flush=True)
        for j,k in enumerate(pending,1):
            for attempt in range(4):
                try:
                    resp=l.chat(model,jobs[k])
                    break
                except OSError:
                    if attempt==3: raise
                    time.sleep(5)
            n=l.prompt_tokens(resp)
            assert 0<n<=1952,(k,n)
            raw=resp['message']['content']
            print(json.dumps(dict(key=k,pred=l.first_line(raw),tokens=n,source='fresh',raw=raw,
                                  reason=resp.get('done_reason'))),file=file,flush=True)
            if j%50==0 or j==1:print(j,len(pending),round((time.time()-t)/j,3),'seconds per prompt',flush=True)
    print('Complete',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    reader(*sys.argv[1:])
