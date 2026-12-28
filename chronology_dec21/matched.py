"""Post-review diagnostics. No raw text is written. Run from project root."""
from replay import (ROOT, SOURCE, prepare, key, when, rank, fused, choose, BM25Okapi,
                    Counter, np, json, re, hashlib)
from collections import defaultdict


def components(rows):
    owners = {}
    parents = {r[0]:r[0] for r in rows}
    def find(x):
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    for q, hashes, _ in rows:
        for h in hashes:
            parents[find(q)] = find(owners.setdefault(h, q))
    return sorted(Counter(find(q) for q in parents).values(),reverse=True)


def summary(rows):
    items=[r[2] for r in rows]
    out=dict(n=len(items), types=dict(Counter(x['type'] for x in items)),
             sizes=dict(Counter(x['size'] for x in items)),
             median_oldest_days=float(np.median([x['age'] for x in items])))
    for store in ('full','fifo'):
        out[store]={}
        for method in ('recent','bm25','dense','rrf'):
            hits=[x[store][method] for x in items]
            out[store][method]=dict(complete=sum(h==x['size'] for h,x in zip(hits,items)),
                mean_pct=round(100*sum(h/x['size'] for h,x in zip(hits,items))/len(items),4),
                stages=dict(Counter('unavailable' if not x['available'] else
                                    'evicted' if x[store]['held']<x['size'] else
                                    'too_large' if x['size']>5 else
                                    'miss' if h<x['size'] else 'shown' for h,x in zip(hits,items))))
    return out


def run():
    folder=ROOT/'data/longmemeval'
    raw=(folder/'longmemeval_s_cleaned.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE
    source=[x for x in json.loads(raw) if not x['question_id'].endswith('_abs')]
    texts={x['question'] for x in source}
    texts.update(t['role']+': '+t['content'] for x in source for s in x['haystack_sessions'] for t in s)
    lookup={t:i for i,t in enumerate(sorted(texts))}
    with np.load(folder/'mpnet_embeddings.npz',allow_pickle=False) as z:
        v=z['vectors']
    assert len(v)==len(lookup)
    rows=[]
    supplied=[]
    split=json.loads((ROOT/'results/learned/longmemeval_split.json').read_text())
    train=set(split['train'])
    valid=set(split['validation'])
    tokenize=lambda t: re.findall('[a-z0-9]+', t.lower())
    for x in source:
        q=x['question_id']
        text,targets,end,hashes=prepare(x)
        labels=[when(d) for d,s in zip(x['haystack_dates'],x['haystack_sessions']) if any(t.get('has_answer') for t in s)]
        info=dict(type=x['question_type'],size=len(targets),available=max(targets)<end,
                  age=(when(x['question_date'])-min(labels)).total_seconds()/86400)
        supplied.append((q,{key(json.dumps([(t['role'],t['content']) for t in s])) for s in x['haystack_sessions']},None))
        scores=np.einsum('ij,j->i',v[[lookup[t] for t in text[:end]]],v[lookup[x['question']]],dtype=np.float64)
        tokens=[tokenize(t) for t in text[:end]]
        for name,start in [('full',0),('fifo',max(0,end-50))]:
            dense=rank(scores[start:])
            sparse=rank(BM25Okapi(tokens[start:],k1=1.5,b=.75,epsilon=.25).get_scores(tokenize(x['question']))) if end else dense
            result=dict(held=len(targets.intersection(range(start,end))))
            for method,ranks in [('dense',dense),('bm25',sparse),('rrf',fused(dense,sparse)),('recent',np.arange(end-start,0,-1))]:
                result[method]=len(targets.intersection((np.flatnonzero(ranks<=5)+start).tolist()))
            info[name]=result
        rows.append((q,hashes,info))
    available=[r for r in rows if r[2]['available']]
    assert len(rows)==470 and len(available)==430
    original=json.loads((ROOT/'chronology_dec21/results.json').read_text())['truncated']['hits']
    primary=summary(rows)
    for store in ('full','fifo'):
        for method,result in primary[store].items():
            assert result['complete']==original[store+'_'+method]
    cohorts=[summary(choose(available,str(i)+'/')) for i in range(100)]
    for c in cohorts:
        c.pop('full')
    def leakage(group):
        pool=set().union(*(h for q,h,_ in supplied if q in group))
        return sum(bool(pool & h) for q,h,_ in supplied if q in split['test'])
    return dict(primary=primary,available=summary(available),fixed=summary(choose(available,'')),
                components=components(rows),available_components=components(available),
                supplied_components=components(supplied),test_shared_train=leakage(train),
                test_shared_train_or_val=leakage(train|valid),orders=cohorts,
                per_question={q:info for q,_,info in rows})


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':')))
