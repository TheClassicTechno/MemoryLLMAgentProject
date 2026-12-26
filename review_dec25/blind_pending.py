"""Blind union of possible hand-check samples. No inferred labels enter the study cache."""
from pathlib import Path
import sys, csv, json, random, itertools
root=Path(__file__).resolve().parents[2]
task=root/'MemoryLLMAgentProject-task4run'
sys.path.insert(0,str(task/'neurips_experiments'))
import locomo_reader_study as s
p=s.paths(task/'results/naacl','qwen3.5:9b')
rows=s.score_records(s.load_jsonl(p['records']),s.judge_index(p['judge']))
def key(r):
    return s.triple_key(r['question'],r['gold'],r['prediction'])
missing=sorted({key(r) for r in rows if r['judge'] is None})
assert len(missing)==2
pool={key(r):r for r in rows if r['prediction']}
required=s.fallback_keys(p['judge']) | set(missing)
included=set(required)
for bits in itertools.product([0,1],repeat=len(missing)):
    scenario=dict(zip(missing,bits))
    candidates=[dict(r,judge=scenario[key(r)]) if r['judge'] is None else r for r in rows]
    sample=s.sample_hand_check(candidates)
    assert len(sample)==50
    included.update(it['key'] for it in sample)
order=sorted(included)
random.Random(s.SELECTION_SEED+1).shuffle(order)
out=root/'MemoryLLMAgentProject/data/task4_pending'
out.mkdir(mode=0o700)
with (out/'nick.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['item','question','gold_answer','generated_answer','label','note'])
    for i,k in enumerate(order,1):
        r=pool[k]
        w.writerow([i,r['question'],r['gold'],r['prediction'],'',''])
(out/'private_mapping.json').write_text(json.dumps(dict(enumerate(order,1))))
with (out/'nick.csv').open() as f:
    check=list(csv.DictReader(f))
assert len(check)==len(order) and all(not x['label'] and not x['note'] for x in check)
assert all(s.triple_key(x['question'],x['gold_answer'],x['generated_answer'])==k for x,k in zip(check,order))
print(len(included),'unique triples, including',len(required),'fallback or unresolved items')
