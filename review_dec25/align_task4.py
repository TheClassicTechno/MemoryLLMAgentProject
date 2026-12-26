"""Check the blinded sheet offline. Keep human-only verdicts out of Gemini scores."""
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
task = root / 'MemoryLLMAgentProject-task4run'
sys.path.insert(0, str(task / 'neurips_experiments'))
import locomo_reader_study as study

folder = root / 'MemoryLLMAgentProject/data/task4_pending'
cache = folder / 'judge_dec25.jsonl'
if hashlib.sha256(cache.read_bytes()).hexdigest() != '1387ea45700aee11c9aad47e144697be2e0d4b8ba9f98c6bea3371900a639626':
    sys.exit('Unexpected snapshot')
judged = study.judge_index(cache)
paths = study.paths(task / 'results/naacl', 'qwen3.5:9b')
rows = study.score_records(study.load_jsonl(paths['records']), judged)
missing = {study.triple_key(r['question'], r['gold'], r['prediction']): r['condition']
           for r in rows if r['judge'] is None}
fallback = study.fallback_keys(cache)
sample = study.add_fallback_items(study.sample_hand_check(rows), rows, fallback)
mapping = json.loads((folder / 'private_mapping.json').read_text())
if len(judged) != 5119 or len(missing) != 2 or len(fallback) != 138:
    sys.exit('Unexpected judgment counts')
if not (set(missing) | {r['key'] for r in sample}) <= set(mapping.values()):
    sys.exit('The sheet does not cover the audit')
check_only = sys.argv[1:] == ['--check']
if len(sys.argv) != 2:
    sys.exit('Pass --check or the completed CSV path')
with (folder / 'nick.csv' if check_only else Path(sys.argv[1])).open(newline='') as f:
    source = list(csv.DictReader(f))
if len(source) != len(mapping) or {r['item'] for r in source} != set(mapping):
    sys.exit('Missing, extra or duplicate items')
labels = {}
for row in source:
    key = study.triple_key(row['question'], row['gold_answer'], row['generated_answer'])
    if mapping[row['item']] != key:
        sys.exit('Item text changed')
    label = row['label'].strip().upper()
    if label not in ([''] if check_only else ['CORRECT', 'WRONG']):
        sys.exit('Missing or invalid label')
    labels[key] = label
if check_only:
    print(len(labels), 'blinded items, including both unresolved triples and all fallback cases')
    sys.exit(0)

# The study's sample function skips missing labels. No human-only case enters agreement.
with tempfile.TemporaryDirectory() as tmp:
    annotations, answer_key = Path(tmp)/'annotations.csv', Path(tmp)/'key.json'
    answer_key.write_text(json.dumps({'items': sample}))
    with annotations.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['item', 'label'])
        writer.writerows((r['item'], labels[r['key']]) for r in sample)
    result = study.hand_check_agreement(annotations, answer_key)
print(json.dumps({'available_case_agreement': result,
                  'human_only': {arm: labels[k] for k,arm in missing.items()}}, indent=2))
