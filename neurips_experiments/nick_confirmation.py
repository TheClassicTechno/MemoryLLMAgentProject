"""Prospective date-answer transfer test using independent LongMemEval sessions."""
import hashlib
import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

from nick_followup import ROOT, READER, WRITER, append, generate, rows
from score_nick_followup import anchored_answer, canonical

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'results/nick_confirmation'
DATA = ROOT / 'data/longmemeval/longmemeval_s_cleaned.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calendar_day(d):
    return d.strftime('%d %B %Y').lstrip('0')


def run():
    files = [Path(__file__), HERE / 'score_nick_followup.py', HERE / 'nick_followup.py', DATA]
    hashes = {p.name: digest(p) for p in files}
    manifest = OUT / 'protocol.json'
    data = json.loads(DATA.read_text())
    cases = []
    for x in data:
        if (x['question_type'] != 'temporal-reasoning' or len(x['answer_session_ids']) != 1
                or x['question_id'].endswith('_abs') or not x['question'].startswith('How many days ago did I ')):
            continue
        index = x['haystack_session_ids'].index(x['answer_session_ids'][0])
        utterances = '\n'.join(t['content'] for t in x['haystack_sessions'][index] if t['role'] == 'user')
        question_day = datetime.strptime(x['question_date'][:10], '%Y/%m/%d')
        # Benchmark gold lists the elapsed-day count first. An inclusive count, where
        # supplied, denotes the same event day under a different counting convention.
        days = int(re.match(r'^(\d+) days', str(x['answer']))[1])
        cases.append(dict(id=x['question_id'], sid=x['answer_session_ids'][0], text=utterances,
                          date=calendar_day(datetime.strptime(x['haystack_dates'][index][:10], '%Y/%m/%d')),
                          question=x['question'].replace('How many days ago did I ', 'On what date did I ', 1),
                          gold=calendar_day(question_day - timedelta(days=days))))
    assert len({c['sid'] for c in cases}) == len(cases) and cases
    protocol = dict(hashes=hashes, cases=[{k:v for k,v in c.items() if k != 'text'} for c in cases],
                    primary='paired calendar-normalized exact match, dated plus frozen resolver versus undated',
                    secondary='dated reader alone', writer='one question-blind 35-word note per support session')
    if manifest.exists():
        assert json.loads(manifest.read_text()) == protocol
    else:
        with manifest.open('x') as f:
            json.dump(protocol, f, indent=2)
    path = OUT / 'predictions.jsonl'
    done = {r['id'] for r in rows(path)}
    rng = random.Random(42)
    for c in cases:
        order = rng.sample([False,True], 2)
        if c['id'] in done:
            continue
        note = ' '.join(generate(WRITER, c['text']).split()[:35])
        answers = {}
        for dated in order:
            prefix = f"Source conversation session: {c['date']}\n" if dated else ''
            ans = generate(READER, prefix + f"Notes:\n{note}\nQuestion: {c['question']}")
            answers['dated' if dated else 'undated'] = ans
        resolved = anchored_answer(dict(answer=answers['dated'], date=c['date'], dated=True))
        append(path, dict(id=c['id'], note=note, answers=answers, resolved=resolved,
                          correct=[a == canonical(c['gold']) for a in
                                   (canonical(answers['undated']),canonical(answers['dated']),resolved)]))
    records = rows(path)
    assert sorted(r['id'] for r in records) == sorted(c['id'] for c in cases)
    print(len(records), [sum(r['correct'][i] for r in records) for i in range(3)])


if __name__ == '__main__':
    run()
