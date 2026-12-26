"""Refit the frozen logistic baseline and check test retention. Pass the project root, then optionally a conversation-count output path."""
from pathlib import Path
from collections import Counter
import sys,json,numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'neurips_experiments'))
import learned_retention_test as t
qs,split,by_id,emb=t.load_all()
val=json.loads(t.VAL.read_text())
ref=json.loads(t.OUT.read_text())
C=val['selected']['L1_C']
X,y=t.S.train_matrix([by_id[i] for i in split['train']],emb)
model=LogisticRegression(C=C,class_weight='balanced',max_iter=5000).fit(X,y)
assert model.n_iter_[0]<5000 and np.isfinite(model.coef_).all()
def scores(x):
    result=model.decision_function(x)
    reference=np.einsum('ij,j->i',x,model.coef_[0])+model.intercept_[0]
    assert np.isfinite(result).all() and np.allclose(result,reference,atol=1e-8)
    return result
scores(X)
out=dict(C=C,n=len(y),positives=int(y.sum()))
del X,y
for subset in ('test_all','test_clean','test_strict'):
    population=split['test' if subset=='test_all' else subset]
    hit=base=0
    for qid in population:
        q=by_id[qid]
        turns=q['turns']
        score=scores(t.lr.features(turns,emb))
        hit+=t.S.strict(t.lr.topk_by_score(turns,score,50),q['evidence'])
        base+=t.S.strict(t.lr.user_recency(turns,50),q['evidence'])
    row=ref['longmemeval']['L1'][subset]['50']
    assert np.isclose(hit/len(population),row['strict'])
    assert np.isclose(base/len(population),row['best_baseline_strict']) and row['best_baseline']=='user_recency'
    out[subset]=dict(n=len(population),logistic=int(hit),user_recency=int(base))
print(out,file=sys.stderr,flush=True)
convs,primary=t.locomo_setup()
texts={t.content for ts in primary for t in ts}|{t.content for c in convs for t in c['turns']}
loc=t.locomo_embeddings(texts)
group_counts = {}
for name,groups in [('primary_user_prefix',primary),('secondary_speaker_prefix',[c['turns'] for c in convs])]:
    hits=[]; gaps=[]
    for c,turns in zip(convs,groups):
        buf=t.lr.topk_by_score(turns,scores(t.lr.features(turns,loc)),50)
        counts=Counter(q['evidence'] for q in c['qs'])
        best={x for x,_ in counts.most_common(50)}
        h=[int(t.LS.cites_any(buf,q['evidence'])) for q in c['qs']]
        hits.append(h)
        gaps.append([int(q['evidence'] in best)-a for q,a in zip(c['qs'],h)])
    group_counts[name] = [dict(n=len(h), hits=sum(h), oracle=sum(h)+sum(g))
                          for h, g in zip(hits, gaps)]
    saved=ref['locomo'][name]['L1']['50']
    assert t.pooled(hits)==saved['retention'] and np.allclose(t.boot_groups(hits),saved['ci95'])
    out[name]=dict(retention=t.pooled(hits),ci=t.boot_groups(hits),gap=t.pooled(gaps),gap_ci=t.boot_groups(gaps))
print(json.dumps(out,indent=2))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(group_counts, indent=2)+'\n')
