"""ConvoMem external pilot. Rebuild the earlier sample, then require disjoint messages."""
import sys, hashlib, json, random, re
from pathlib import Path
from collections import Counter
from rank_bm25 import BM25Okapi
ROOT=Path(__file__).parent

def tokens(s):
    return re.findall(r'[a-z0-9]+',s.casefold())

def cases(folder):
    people=set()
    for f in sorted(folder.glob("*_*.json")):
        rows=json.loads(f.read_text())["evidence_items"]
        ids={r['personId'] for r in rows}
        if len(ids)!=1 or people&ids:raise ValueError("repeated or mixed persona")
        people.update(ids)
        rand=random.Random(20261220+len(people))
        rand.shuffle(rows)
        pool=[];seen=set()
        for r in rows:
            c=r['conversations'][0]['messages']
            if str(c) in seen:continue
            seen.add(str(c))
            if len(r['conversations'])!=1 or len(r['message_evidences'])!=1:continue
            e=r['message_evidences'][0]['text']
            if sum(m['text']==e for m in c)==1:pool.append(r)
        if not pool:continue
        target=pool[0]
        e=target['message_evidences'][0]['text']
        sessions=[r['conversations'][0]['messages'] for r in pool]
        rand.shuffle(sessions)
        msgs=[m['text'] for s in sessions for m in s]
        if msgs.count(e)!=1 or len(msgs)<100:continue
        i=msgs.index(e)
        start=rand.randint(max(0,i-99),min(i,len(msgs)-100))
        yield target['question'],msgs[start:start+100],i-start

def disjoint(rows):
    seen=set()
    for q,ms,i in rows:
        keys={tuple(tokens(x)) for x in ms+[q]}
        if () in keys or keys & seen: continue
        seen.update(keys)
        yield q,ms,i

def hits(q,ms,i):
    for k in (0,50):
        scores=BM25Okapi([tokens(t) for t in ms[k:]]).get_scores(tokens(q))
        yield int(i-k in sorted(range(len(scores)),key=lambda j:-scores[j])[:5])

def run(folder,cache):
    raw=list(cases(folder))
    dense=json.loads(cache.read_text())
    if len(raw)!=86 or len(dense)!=86:raise ValueError("sample changed")
    lookup={}
    for (q,ms,i),r in zip(raw,dense):
        if r[:2]!=[hashlib.sha256(q.encode()).hexdigest(),i] or q in lookup:raise ValueError("cache changed")
        lookup[q]=r[2:]+list(hits(q,ms,i))
    result={}
    for name,group in [('all',raw),('disjoint',list(disjoint(raw)))]:
        result[name]=dict(n=len(group),**dict(zip(['dense_full','dense_fifo','recent','bm25_full','bm25_fifo'],
                   map(sum,zip(*(lookup[q] for q,ms,i in group))))))
    return result

if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
