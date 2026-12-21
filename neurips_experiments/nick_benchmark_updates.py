"""Paired old/current probes on benchmark histories with explicit dual golds.

Use user utterances from both labeled support sessions. Freeze notes before
asking either probe. Keep an uncompressed control with the same utterances.
"""
import json
from nick_followup import OUT, ROOT, READER, WRITER, append, generate, rows

CASES = {
    '07741c44': [('Where did I initially keep my old sneakers?', 'under my bed'),
                 ('Where do I currently keep my old sneakers?', 'in a shoe rack in my closet')],
    '031748ae': [('How many engineers did I lead when I just started my Senior Software Engineer role?', '4'),
                 ('How many engineers do I lead now?', '5')],
    'f685340e': [('How frequently did I previously play tennis with my friends at the local park?', 'every week'),
                 ('How frequently do I currently play tennis with my friends at the local park?', 'every other week')],
    'c6853660': [('What was my previous limit on cups of coffee in the morning?', 'one cup'),
                 ('What is my current limit on cups of coffee in the morning?', 'two cups')],
}


def run():
    path = OUT / 'benchmark_updates.jsonl'
    done = {r['id'] for r in rows(path)}
    data = json.loads((ROOT / 'data/longmemeval/longmemeval_s_cleaned.json').read_text())
    for x in data:
        qid = x['question_id']
        if qid not in CASES or qid in done:
            continue
        sessions = []
        history = zip(x['haystack_session_ids'], x['haystack_dates'], x['haystack_sessions'])
        for sid, date, turns in history:
            if sid in x['answer_session_ids']:
                utterances = '\n'.join(t['content'] for t in turns if t['role'] == 'user')
                sessions.append(f'Conversation on {date}:\n{utterances}')
        assert len(sessions) == 2
        raw = '\n'.join(sessions)
        assert len(raw.encode()) < 10500
        note = ''
        snapshots = []
        for session in sessions:
            note = ' '.join(generate(WRITER, f'Previous note: {note}\nNew session: {session}').split()[:35])
            snapshots.append(note)
        outputs = {}
        for condition, context in [('compressed', note), ('raw', raw)]:
            outputs[condition] = [generate(READER, f'Notes: {context}\nQuestion: {q}') for q, _ in CASES[qid]]
        append(path, dict(id=qid, sessions=x['answer_session_ids'], probes=CASES[qid],
                          snapshots=snapshots, answers=outputs))


if __name__ == '__main__':
    run()
