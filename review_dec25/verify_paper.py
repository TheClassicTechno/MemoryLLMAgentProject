"""Read-only manuscript checks. Run with assertions enabled after compiling ACL."""
from pathlib import Path
from collections import defaultdict
import json, re, sys, statistics, tempfile, contextlib, io
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'neurips_experiments'))
import update_study as u, update_study_posthoc as post
import random_control
from llm_answer_study import normalize
if not __debug__:raise RuntimeError("Assertions are required")
def read(name):
    return json.loads((root/name).read_text())
def rows(name):
    return [json.loads(x) for x in (root/name).read_text().splitlines()]
d=root/'NAACL/submission'
s=(d/'main.tex').read_text()
aux=(d/'main.aux').read_text()
bib=re.findall(r'@\w+\{([^,]+),',(d/'custom.bib').read_text())
keys=set(','.join(re.findall(r'\\citation\{([^}]+)\}',aux)).split(','))
assert len(bib)==len(set(bib)) and set(bib)==keys
assert set(re.findall(r'\\bibcite\{([^}]+)\}',aux))==keys
print(len(keys),'unique cited keys, all resolved')
import argparse, paired_counts
parser = argparse.ArgumentParser()
parser.add_argument('--public', action='store_true', help='Use committed evidence only')
public = parser.parse_args().public
paired_counts.verify(read('review_dec25/paired_counts.json'))
assert random_control.run(public=public)==read('review_dec25/random_control.json')
if public:
    print('Using SQuAD target positions and paired reader counts. Skipping private exposure records.')
import numpy as np
token = read('review_dec25/token_audit.json')
trace = token['trace']
assert len(trace)==10 and all(x['used']<=x['cap']<x['next_total'] for x in trace)
counts = np.array([[x[k] for k in ('n','raw','derived')] for x in trace])
n,raw,derived=counts.sum(axis=0)
assert (n,raw,derived)==(token['n'],token['raw'],token['derived'])
assert token['gain_pp']==100*(derived-raw)/n
draws = np.random.default_rng(42).choice(10,(10000,10))
total,left,right = counts[draws].sum(axis=1).T
np.testing.assert_allclose(np.percentile(100*(right-left)/total,[2.5,97.5]),token['ci95'],rtol=0,atol=1e-12)
refit = read('review_dec25/refit.json')
groups = read('review_dec25/refit_counts.json')
assert set(groups)=={'primary_user_prefix','secondary_speaker_prefix'}
for name, cluster in groups.items():
    assert len(cluster)==10
    counts = np.array([[x[k] for k in ('n','hits','oracle')] for x in cluster])
    assert all(0<=h<=o<=n for n,h,o in counts)
    n,h,o=counts.sum(axis=0)
    assert n==1122 and h/n==refit[name]['retention'] and (o-h)/n==refit[name]['gap']
    draws=np.random.default_rng(1).integers(0,10,size=(2000,10))
    total,hits,best=counts[draws].sum(axis=1).T
    for values,key in [(hits,'ci'),(best-hits,'gap_ci')]:
        np.testing.assert_allclose(np.percentile(values/total,[2.5,97.5]),refit[name][key],rtol=0,atol=1e-12)
print('Random seeds, token caps, learned transfer and paired oracle gaps verified')
a=read('results/neurips/squad_stream_results_task3.json')
b=a['matrix']['recency']
assert b['dense']['recall']==b['oracle']['recall']==b['dense']['retention_rate']
assert a['gap_to_oracle']['recency']['dense']['gap']==0
def estimate(x,k):
    l,h=x['ci95']
    return f"${100*x[k]:.1f}$ pp $[{100*l:.1f},{100*h:.1f}]$"
assert 'Jaccard improved on recency by '+estimate(a['contrasts']['jaccard_vs_recency_given_recency_buffer'],'diff') in s
assert 'Dense retrieval gained '+estimate(a['gap_to_oracle']['recency']['recency'],'gap')+' over recency' in s
print('SQuAD paired estimates and intervals match selector identities')
for file in ('neurips/llm_answer_records.jsonl','naacl/llm_answer_records_qwen3.5_9b.jsonl'):
    answers=rows('results/'+file)
    assert len(answers)==len({(x['episode_id'],x['question_id'],x['condition']) for x in answers})==1500
    for x in answers:
        assert x['correct']==(normalize(x['prediction'])==normalize(x['gold']))
print('3000 synthetic exact matches rescored')
updates=rows('results/naacl/update_study_records.jsonl')
assert all(u.outcome(x['prediction'],x['new'],x['old'] or '\x00never')==x['outcome'] for x in updates)
saved=read('results/naacl/update_study.json')
saved.pop('runtime_s')
assert json.loads(json.dumps(u.summarize(updates)))==saved
with tempfile.TemporaryDirectory() as tmp:
    post.OUT=Path(tmp)/'post.json'
    with contextlib.redirect_stdout(io.StringIO()):post.main()
    assert json.loads(post.OUT.read_text())==read('results/naacl/update_study_posthoc_lenient.json')
print(len(updates),'update outcomes, primary and lenient summaries reproduced')
r=read('review_dec25/reader.json')
for pair in r['contrasts'].values():
    x=pair['judge']
    lo,hi=x['all_row_bounds']
    assert f"{x['n']:,} & {100*x['diff']:.2f} & {100*lo:.2f}--{100*hi:.2f}" in s
if not public:
    records=rows(root.parent/'MemoryLLMAgentProject-task4run/results/naacl/locomo_reader_records_qwen3.5_9b.jsonl')
    tokens=defaultdict(list)
    for x in records:
        tokens[x['condition']].append(x['prompt_tokens'])
        assert bool(x['evidence_present'])==(x['evidence'] in x['exposed'])
        assert len(x['exposed'])=={'no_memory':0,'evidence_only':1}.get(x['condition'],5)
    assert len(tokens)==6 and all(len(t)==1122 for t in tokens.values())
    for k,t in tokens.items():print(k, min(t),statistics.median(t),max(t))
    assert max(max(t) for t in tokens.values())<=1952
    print('All four judged contrasts and bounds agree. 6732 exposure records checked.')

# Each handwritten appendix row is parsed at the precision used in print.
import csv
checked=0
def check(label,expected,places=1,doc=s):
    global checked
    body=doc.split('\\label{tab:'+label+'}',1)[0].rsplit('\\begin{tabular}',1)[1]
    body=body.split('\\midrule',1)[1].split('\\bottomrule',1)[0]
    body=body.replace('BM25 &','BM &').replace('MPNet &','Model &')
    numbers=[[float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',line)] for line in body.splitlines() if '&' in line]
    assert len(numbers)==len(expected),(label,numbers)
    for actual,want in zip(numbers,expected):
        assert len(actual)==len(want) and all(abs(x-y)<=.5*10**-places+1e-8 for x,y in zip(actual,want)),(label,actual,want)
        checked+=len(want)
    print(label,len(numbers),'rows')
check('locomo-conv',[[x['cid']+1,x['n_questions']]+[100*x[k] for k in ('access','query','obs_minus_raw_dense','provenance_coverage','judge_coverage')] for x in read('results/naacl/locomo_per_conversation.json')['per_conversation']])
bytype=read('results/extensions/longmemeval_stream_results.json')['by_type_headline']
types=[]
for x in csv.DictReader((root/'results/naacl/longmemeval_by_type.csv').open()):
    if x['K']=='50':
        ret=30/470 if x['type']=='all' else bytype[x['type']]['recency+dense']['retention']
        types.append([int(x['n']),100*ret]+[float(x[k]) for k in ('mixed_pp','access_pp','access_lo','access_hi','qaware_pp','qaware_lo','qaware_hi')])
check('lme-type',types)
extra=read('results/naacl/update_study_posthoc_lenient.json')
check('update-g1',[[100*x[k] for x,ks in [(saved['G1'][key],['current','stale','abstain','other']),(extra['G1'][key],['current','stale'])] for k in ks] for key in ('A_current','B_stale','C_both','D_neither')])
check('update-g2',[[100*v for v in [saved['G2'][key]['current_accuracy'][0],saved['G2'][key]['state_both'],saved['G2'][key]['outcome_stale'],saved['G2_ordinary'][key]['current_accuracy'][0]]] for key in ('keep_all+dense','recency+dense','recency+recency')])
r=read('robustness_dec19/results.json')
check('accessinteraction',[[k,x[field],*x['interval_pp']] for k,x,field in [(5,r['synthetic']['5'],'interaction_pp'),(50,r['locomo_K50'],'pooled_pp'),(50,r['longmemeval']['50'],'interaction_pp')]],2)
h=read('chronology_dec21/results.json')['truncated']['hits']
check('truncated',[[h[store+'_'+m] for store in ('full','fifo','diverse')] for m in ('recent','dense','bm25','rrf','retained')],0,(d/'chronology.tex').read_text())
c=(d/'convomem.tex').read_text()
transfer=read('extensions_dec20/transfer.json')
check('convomem',[[sum(x['position']>=95 for x in transfer)]*4]+[[sum(x[m+str(k)] for x in transfer) for k in ks] for m,ks in [('lexical',[25,50,75,100]),('dense',[25,50,75,100]),('exact',[50,100])]],0,c)
down=read('checks_dec21/downstream.json')
def counts(method):
    return [sum(x[field] or 0 for x in down if x['method']==method and x['k']==k) for k in (50,100,10) for field in ('hit','exact','unknown')]
check('fixedreader',[counts(m) for m in ('dense','bm25','fusion','recent')],0,c)
print(checked,'additional table numbers match at printed precision')
