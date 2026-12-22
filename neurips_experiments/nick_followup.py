"""Paired source-date reader test and controlled two-session relocation pilot."""
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/nick_followup'
MODEL = 'qwen3.5:9b'
READER = ('Answer the question using only the notes. Give only the short answer. '
          'If the notes do not establish the answer, say unknown.')
WRITER = ('Maintain a memory note for future unknown questions. Write at most 35 words. '
          'Keep concrete facts, dates and changes. Output only the note.')


def generate(system, prompt):
    body = dict(model=MODEL, stream=False, think=False,
                messages=[dict(role='system', content=system), dict(role='user', content=prompt)],
                options=dict(temperature=0, seed=42, num_predict=128, num_ctx=4096))
    req = urllib.request.Request('http://localhost:11434/api/chat',
                                 data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    if result['done_reason'] != 'stop' or not result['message']['content'].strip():
        raise ValueError(result)
    return result['message']['content'].strip()


def norm(s):
    return ' '.join(re.findall(r'[a-z0-9]+', str(s).lower()))


def append(path, row):
    with path.open('a') as file:
        file.write(json.dumps(row) + '\n')


def moves():
    path = OUT / 'moves.jsonl'
    seen = {r['id'] for r in rows(path)}
    cities = ['Denver', 'Portland', 'Boston', 'Phoenix', 'Atlanta', 'Dallas',
              'Raleigh', 'Seattle', 'Tucson', 'Austin', 'Chicago', 'Miami']
    for i, old in enumerate(cities):
        if i in seen:
            continue
        new = cities[(i + 5) % len(cities)]
        first = f'March 2. Sam: I live in {old}. My pottery class meets on Saturdays. Lee: How is it going? Sam: I just finished a bowl.'
        second = f'July 8. Lee: How are you settling in? Sam: I moved to {new} last month. I found a studio nearby and started making mugs.'
        previous = generate(WRITER, first)
        note = ' '.join(generate(WRITER, f'Previous note: {previous}\nNew session: {second}').split()[:35])
        questions = ['Where does Sam live now?', 'Where did Sam live before the move?']
        answers = [generate(READER, f'Notes: {note}\nQuestion: {q}') for q in questions]
        append(path, dict(id=i, old=old, new=new, first=first, second=second, previous=previous,
                          note=note, questions=questions, answers=answers))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def dates():
    path = OUT / 'dates.jsonl'
    seen = {(r['cid'], r['qi'], r['dated']) for r in rows(path)}
    data = json.loads((ROOT / 'data/locomo/locomo10.json').read_text())
    raw = rows(ROOT / 'results/naacl/locomo_provenance_raw.jsonl')
    key = json.loads((ROOT / 'results/naacl/judge_audit/key.json').read_text())['items']
    tagged = {(key[k]['cid'], key[k]['qi']) for k in ('M012', 'M032', 'M043', 'M063')}
    rng = random.Random(42)
    for r in sorted(raw, key=lambda x: (x['cid'], x['qi'])):
        x = data[r['cid']]
        candidates = [q for q in x['qa'] if q['category'] != 5 and q['question'] == r['question'] and q.get('evidence') == [r['evidence']]]
        assert candidates and len({q['category'] for q in candidates}) == 1
        category = candidates[0]['category']
        if category != 2 and (r['cid'], r['qi']) not in tagged:
            continue
        sk = f"session_{r['session']}"
        notes = '\n'.join(t for items in x['observation'][sk + '_observation'].values() for t, _ in items)
        date = x['conversation'][sk + '_date_time']
        for dated in rng.sample([False, True], 2):
            if (r['cid'], r['qi'], dated) in seen:
                continue
            prefix = f'Source conversation session: {date}\n' if dated else ''
            answer = generate(READER, prefix + 'Notes:\n' + notes + '\nQuestion: ' + r['question'])
            append(path, dict(cid=r['cid'], qi=r['qi'], category=category, dated=dated, date=date,
                              question=r['question'], gold=r['answer'], answer=answer))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    moves()
    dates()
